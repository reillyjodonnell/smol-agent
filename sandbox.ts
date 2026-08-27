// sandbox.ts — trusted host-side lifecycle manager.
//
// The agent's source directory is bind-mounted at /workspace, so the files it
// edits ARE the files on your disk: no seeding, no syncing, and `git diff`
// after a session shows exactly what it changed.
//
// What stays outside the mount is the point of the mount being narrow. The
// repository root — .git, .env, and this supervisor — is never exposed to the
// guest, so a self-edit cannot reach the host by writing a git hook.
//
// Normal exit stops the VM and preserves everything.
// resetSandbox() is the only operation that destroys the agent's home.

import { basename } from "node:path";

const IMAGE = "oven/bun:1"; // Pin to a digest before distributing.

const ALLOWED_HOSTS = ["api.anthropic.com", "registry.npmjs.org"];

// The guest exits with this when it has edited its own source and wants to be
// relaunched. Keep in sync with agent.ts.
const RESTART_EXIT_CODE = 75;

// Backstop against an agent that restart-loops itself forever.
const MAX_HOT_RELOADS = 10;

// Where the mounted source directory appears inside the guest.
const GUEST_WORKSPACE = "/workspace";

// Guest-local snapshot of the last runtime that booted. Outside the mount, so
// it survives a self-edit and vanishes with the VM. Keep in sync with agent.ts.
const GUEST_LAST_GOOD = "/tmp/agent-last-good";

type RunResult = {
  exitCode: number;
  stdout: string;
  stderr: string;
};

type Sandbox = {
  machineName: string;
  created: boolean;
};

function minimalHostEnv(
  additional: Record<string, string> = {},
): Record<string, string> {
  const path = process.env.PATH;
  const home = process.env.HOME;

  if (!path || !home) {
    throw new Error("PATH and HOME must be available");
  }

  return {
    PATH: path,
    HOME: home,
    TMPDIR: process.env.TMPDIR ?? "/tmp",
    ...additional,
  };
}

async function run(
  command: string[],
  options: {
    timeoutMs?: number;
    env?: Record<string, string>;
  } = {},
): Promise<RunResult> {
  const child = Bun.spawn({
    cmd: command,
    env: options.env ?? minimalHostEnv(),
    stdin: "ignore",
    stdout: "pipe",
    stderr: "pipe",
    timeout: options.timeoutMs ?? 600_000,
    killSignal: "SIGKILL",
  });

  const [exitCode, stdout, stderr] = await Promise.all([
    child.exited,
    new Response(child.stdout).text(),
    new Response(child.stderr).text(),
  ]);

  return { exitCode, stdout, stderr };
}

function must(result: RunResult, operation: string): RunResult {
  if (result.exitCode !== 0) {
    const message =
      result.stderr.trim() || result.stdout.trim() || "Unknown error";

    throw new Error(`${operation} failed (${result.exitCode}): ${message}`);
  }

  return result;
}

// --volume is deliberately absent: this file mounts the agent's source
// directory and nothing else. Everything still listed here would hand the guest
// a route to the host that the narrow mount is designed to deny.
const FORBIDDEN_CAPABILITIES = new Set([
  "--ssh-agent",
  "--docker-socket",
  "--port",
  "-p",
]);

function smolvm(args: string[], timeoutMs = 600_000): Promise<RunResult> {
  for (const argument of args) {
    if (FORBIDDEN_CAPABILITIES.has(argument)) {
      throw new Error(`Refusing forbidden VM capability: ${argument}`);
    }
  }

  return run(["smolvm", ...args], { timeoutMs });
}

/**
 * The sandbox's identity is derived from the directory it mounts, so the VM
 * registry is the only state store. Same directory always means same machine;
 * nothing on disk to persist, validate, or fall out of sync.
 *
 * Moving the project directory therefore earns a fresh sandbox and orphans the
 * old one — which is also what correctness requires, since a machine's mount
 * path is fixed at creation and would otherwise point somewhere stale.
 */
function machineNameFor(agentSourceDirectory: string): string {
  const slug = basename(agentSourceDirectory)
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .slice(0, 24);

  const digest = Bun.hash(agentSourceDirectory).toString(16).slice(0, 8);

  return `agent-${slug}-${digest}`;
}

type MachineRecord = {
  name: string;
  mounts: number;
};

/** The registry's record for a machine, or null when it does not exist. */
async function inspect(machineName: string): Promise<MachineRecord | null> {
  const result = await smolvm(["machine", "ls", "--json"], 60_000);

  if (result.exitCode !== 0) return null;

  try {
    const machines = JSON.parse(result.stdout) as MachineRecord[];

    return machines.find((machine) => machine.name === machineName) ?? null;
  } catch {
    return null;
  }
}

export async function ensureSandbox(
  agentSourceDirectory: string,
): Promise<Sandbox> {
  const machineName = machineNameFor(agentSourceDirectory);
  const existing = await inspect(machineName);

  // A machine from before the mount existed carries a stale private copy of the
  // source. Recreating is the migration: the mount makes the VM disposable, and
  // everything worth keeping is already on the host.
  if (existing && existing.mounts === 0) {
    console.log("↻ recreating sandbox to mount your agent source");
    await resetSandbox(machineName);
  }

  const created = !existing || existing.mounts === 0;

  if (created) {
    must(
      await smolvm([
        "machine",
        "create",
        "--name",
        machineName,
        "--image",
        IMAGE,
        "--cpus",
        "2",
        "--mem",
        "2048",
        "--volume",
        `${agentSourceDirectory}:${GUEST_WORKSPACE}`,
        "--net",
        ...ALLOWED_HOSTS.flatMap((host) => ["--allow-host", host]),
      ]),
      "create sandbox",
    );
  }

  const start = await smolvm(["machine", "start", "--name", machineName]);

  const alreadyRunning = /already (running|started)/i.test(
    `${start.stdout}\n${start.stderr}`,
  );

  if (start.exitCode !== 0 && !alreadyRunning) {
    must(start, "start sandbox");
  }

  return {
    machineName,
    created,
  };
}

/**
 * Runs the actual agent inside its persistent VM.
 *
 * SECURITY TRADEOFF:
 * The Anthropic key exists inside the guest while the agent is running.
 * Use a dedicated, limited key until you build a host inference broker.
 */
export async function launchAgent(machineName: string): Promise<number> {
  const apiKey = process.env.ANTHROPIC_API_KEY;

  if (!apiKey) {
    throw new Error("ANTHROPIC_API_KEY is required");
  }

  const child = Bun.spawn({
    cmd: [
      "smolvm",
      "machine",
      "exec",
      "--name",
      machineName,
      "--secret-env",
      "ANTHROPIC_API_KEY=ANTHROPIC_API_KEY",
      "-it",
      "--",
      "bun",
      "run",
      `${GUEST_WORKSPACE}/agent.ts`,
    ],
    env: minimalHostEnv({
      ANTHROPIC_API_KEY: apiKey,
    }),
    stdin: "inherit",
    stdout: "inherit",
    stderr: "inherit",
  });

  return child.exited;
}

/**
 * Normal shutdown. All VM filesystem state survives.
 */
export async function stopSandbox(machineName: string): Promise<void> {
  const result = await smolvm(
    ["machine", "stop", "--name", machineName],
    60_000,
  );

  if (
    result.exitCode !== 0 &&
    !/already stopped|not running/i.test(`${result.stdout}\n${result.stderr}`)
  ) {
    must(result, "stop sandbox");
  }
}

/**
 * Factory reset. Destroys the VM; your source on the host is untouched.
 */
export async function resetSandbox(machineName: string): Promise<void> {
  await stopSandbox(machineName);

  must(
    await smolvm(["machine", "delete", "--name", machineName, "-f"], 60_000),
    "delete sandbox",
  );
}

/**
 * Restores the last runtime that booted. The guest records it on every
 * successful start, into its own /tmp rather than the mount — a snapshot the
 * agent could edit is not an escape hatch. Keep in sync with agent.ts.
 */
async function rollbackToLastGood(machineName: string): Promise<boolean> {
  const result = await smolvm(
    [
      "machine",
      "exec",
      "--name",
      machineName,
      "--",
      "bash",
      "--noprofile",
      "--norc",
      "-c",
      `test -d ${GUEST_LAST_GOOD} && cp ${GUEST_LAST_GOOD}/*.ts ${GUEST_WORKSPACE}/`,
    ],
    60_000,
  );

  return result.exitCode === 0;
}

/**
 * Runs the agent, relaunching it whenever it asks to be restarted after editing
 * its own source. Returns the exit code of the run that finally settled.
 */
export async function smolAgentHotReload(
  machineName: string,
): Promise<number> {
  let reloads = 0;
  let selfEdited = false;

  while (true) {
    const exitCode = await launchAgent(machineName);

    if (exitCode === RESTART_EXIT_CODE) {
      if (reloads >= MAX_HOT_RELOADS) {
        console.error(
          `Refusing to hot reload more than ${MAX_HOT_RELOADS} times`,
        );

        return exitCode;
      }

      reloads += 1;
      selfEdited = true;
      console.log("\u21bb hot reloading smol agent");

      continue;
    }

    // Crashing right after a self-edit means the agent broke its own runtime in
    // a way the build check missed. Put back the last version known to boot,
    // otherwise every future run starts dead. If even that fails, the source is
    // yours on disk now: `git checkout agent/` is the backstop.
    if (exitCode !== 0 && selfEdited) {
      selfEdited = false;

      if (await rollbackToLastGood(machineName)) {
        console.error("\u2717 crashed after self-edit \u2014 rolled back, relaunching");

        continue;
      }
    }

    return exitCode;
  }
}
