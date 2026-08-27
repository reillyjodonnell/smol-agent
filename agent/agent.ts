import type Anthropic from "@anthropic-ai/sdk";
import { unlink } from "node:fs/promises";
import { openPrompt } from "./prompt";

const MODEL = "claude-opus-4-5";
const MAX_TOKENS = 4096;

// Sentinel exit code. The host relaunches the guest when it sees this; any
// other code means "we're done, stop the VM". Keep in sync with index.ts.
const RESTART_EXIT_CODE = 75;

// /workspace is a bind mount of the agent's source directory on the host: the
// files edited here are the user's real files, and nothing else of theirs is
// reachable. Scratch state therefore lives outside it, so a session never
// leaves debris in someone's repository.

// Where a restarting process hands its conversation to its successor.
const SESSION_PATH = "/tmp/agent-session.json";

// Snapshot of the last runtime that actually booted, so a self-inflicted brick
// is recoverable. Written on every successful start; restored by the host.
const LAST_GOOD_DIR = "/tmp/agent-last-good";

type BashInput = {
  command: string;
};

type BashResult = {
  exitCode: number;
  stdout: string;
  stderr: string;
};

async function bash({ command }: BashInput): Promise<BashResult> {
  const child = Bun.spawn({
    cmd: ["bash", "--noprofile", "--norc", "-c", command],
    cwd: "/workspace",
  });

  const [exitCode, stdout, stderr] = await Promise.all([
    child.exited,
    new Response(child.stdout).text(),
    new Response(child.stderr).text(),
  ]);

  return {
    exitCode,
    stdout: stdout.slice(0, 100_000),
    stderr: stderr.slice(0, 100_000),
  };
}

type RestartInput = {
  reason?: string;
};

type RestartResult = {
  restarting: boolean;
  error?: string;
};

// Set by the restart tool, acted on once the current tool batch has finished so
// the transcript we hand over is a valid, complete turn.
let restartReason: string | null = null;

/** Proof the edited runtime at least builds. Returns the error, or null. */
async function smokeTest(): Promise<string | null> {
  const { exitCode, stdout, stderr } = await bash({
    command: "bun build ./agent.ts --target=bun --outfile=/tmp/agent-check.js",
  });

  return exitCode === 0 ? null : (stderr || stdout).slice(0, 4_000);
}

/** Records the running runtime as recoverable. Reaching here means it booted. */
async function markLastGood(): Promise<void> {
  await bash({
    command: `mkdir -p ${LAST_GOOD_DIR} && cp ./*.ts ${LAST_GOOD_DIR}/`,
  });
}

async function restart({ reason }: RestartInput): Promise<RestartResult> {
  const failure = await smokeTest();

  // Refuse rather than exit into a runtime that cannot boot. The model gets the
  // compiler error as a tool result and can fix it without losing the session.
  if (failure) {
    return {
      restarting: false,
      error: `Refusing to restart: /workspace/agent.ts does not build.\n${failure}`,
    };
  }

  restartReason = reason?.trim() || "no reason given";

  return { restarting: true };
}

const toolsLookup = new Map<string, (input: any) => Promise<unknown>>();

toolsLookup.set("bash", bash);
toolsLookup.set("restart", restart);

const tools: Anthropic.Messages.ToolUnion[] = [
  {
    name: "bash",
    description: "Execute a Bash command in the project workspace.",
    input_schema: {
      type: "object",
      properties: {
        command: {
          type: "string",
          description: "The Bash command to execute.",
        },
      },
      required: ["command"],
    },
  },
  {
    name: "restart",
    description:
      "Restart yourself so edits to your own source code take effect. " +
      "Use this after modifying files under /workspace that make up the agent " +
      "runtime (agent.ts, prompt.ts, ...). The conversation is preserved " +
      "across the restart, and you get to speak again once you are back. " +
      "The edited runtime is build-checked first: if it does not compile the " +
      "restart is refused and you get the error back to fix.",
    input_schema: {
      type: "object",
      properties: {
        reason: {
          type: "string",
          description: "Short note on what changed, shown to the user.",
        },
      },
      required: ["reason"],
    },
  },
];

async function callAnthropic(
  messages: Array<Anthropic.MessageParam>,
): Promise<Anthropic.Message> {
  const body: Anthropic.MessageCreateParamsNonStreaming = {
    model: MODEL,
    max_tokens: MAX_TOKENS,
    messages,
    tools,
  };

  const response = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      "x-api-key": process.env.ANTHROPIC_API_KEY!,
      "anthropic-version": "2023-06-01",
    },
    body: JSON.stringify(body),
  });

  if (!response.ok) {
    throw new Error(
      `Anthropic request failed (${response.status}): ${await response.text()}`,
    );
  }

  return (await response.json()) as Anthropic.Message;
}

function printAssistant(message: Anthropic.Message): void {
  for (const block of message.content) {
    if (block.type === "text" && block.text.trim()) {
      console.log(`\nagent> ${block.text.trim()}`);
    } else if (block.type === "tool_use") {
      const input = block.input as Partial<BashInput>;
      console.log(
        `\n[${block.name}] ${input.command ?? JSON.stringify(input)}`,
      );
    }
  }
}

async function runTools(
  message: Anthropic.Message,
): Promise<Anthropic.ToolResultBlockParam[]> {
  const toolResults: Anthropic.ToolResultBlockParam[] = [];

  for (const toolCall of message.content) {
    if (toolCall.type !== "tool_use") continue;

    const tool = toolsLookup.get(toolCall.name);

    try {
      if (!tool) throw new Error(`Unknown tool: ${toolCall.name}`);

      const result = await tool(toolCall.input);

      toolResults.push({
        type: "tool_result",
        tool_use_id: toolCall.id,
        content: JSON.stringify(result),
      });
    } catch (err) {
      toolResults.push({
        type: "tool_result",
        tool_use_id: toolCall.id,
        is_error: true,
        content: err instanceof Error ? err.message : "Unknown tool error",
      });
    }
  }

  return toolResults;
}

/** Drives the model until it stops asking for tools. No turn limit. */
async function runAgentUntilEndTurn(
  messages: Array<Anthropic.MessageParam>,
): Promise<void> {
  while (true) {
    const message = await callAnthropic(messages);

    messages.push({
      role: "assistant",
      content: message.content,
    });

    printAssistant(message);

    if (message.stop_reason !== "tool_use") {
      if (message.stop_reason && message.stop_reason !== "end_turn") {
        console.log(`\n[stopped: ${message.stop_reason}]`);
      }
      return;
    }

    messages.push({
      role: "user",
      content: await runTools(message),
    });

    // Bail out with a complete turn on the transcript; the successor process
    // picks it up from here and answers the pending tool_result.
    if (restartReason !== null) return;
  }
}

/** One-shot transcript hand-off: reading it also consumes it. */
async function loadSession(): Promise<Array<Anthropic.MessageParam>> {
  const file = Bun.file(SESSION_PATH);

  if (!(await file.exists())) return [];

  try {
    const saved = await file.json();

    return Array.isArray(saved) ? (saved as Array<Anthropic.MessageParam>) : [];
  } catch {
    return [];
  } finally {
    await unlink(SESSION_PATH).catch(() => {});
  }
}

async function saveSession(
  messages: Array<Anthropic.MessageParam>,
): Promise<void> {
  await Bun.write(SESSION_PATH, JSON.stringify(messages));
}

/** Runs a turn to completion. Returns false when a restart is pending. */
async function drive(messages: Array<Anthropic.MessageParam>): Promise<boolean> {
  try {
    await runAgentUntilEndTurn(messages);
  } catch (err) {
    console.error(`\nerror: ${err instanceof Error ? err.message : err}`);
  }

  return restartReason === null;
}

const messages = await loadSession();
const resumed = messages.length > 0;
const prompt = openPrompt();

// Ctrl-C at any point ends the session; the host stops the VM on exit.
process.on("SIGINT", () => {
  prompt.close();
  console.log("\nbye");
  process.exit(0);
});

await markLastGood();

console.log(
  resumed
    ? "smol agent restarted — running your edits"
    : "smol agent ready — /exit or Ctrl-C to quit",
);

let restarting = false;

try {
  // A resumed transcript ends on the restart tool_result, so the agent speaks
  // first and reports back before we hand the prompt to the user.
  restarting = resumed && !(await drive(messages));

  while (!restarting) {
    const input = await prompt.ask("\nyou> ");

    if (input === null || input === "/exit") break; // null = stdin closed (Ctrl-D)
    if (input === "") continue;

    messages.push({
      role: "user",
      content: input,
    });

    restarting = !(await drive(messages));
  }
} finally {
  prompt.close();
}

if (restarting) {
  await saveSession(messages);
  console.log(`\n[restarting: ${restartReason}]`);
  process.exit(RESTART_EXIT_CODE);
}
