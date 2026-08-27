import { join } from "node:path";
import {
  ensureSandbox,
  smolAgentHotReload,
  stopSandbox,
} from "./sandbox";

// Only this subdirectory is mounted into the sandbox. The repository around it
// — .git, .env, and this supervisor — stays on the host, out of the agent's
// reach. What the agent edits under agent/ is your working tree: review it with
// `git diff`, commit it, push it, make it yours.
const agentSourceDirectory = join(import.meta.dir, "agent");

// Checked before anything is created, so a missing key costs you an error
// rather than an orphaned VM.
if (!process.env.ANTHROPIC_API_KEY) {
  console.error(
    "ANTHROPIC_API_KEY is required.\n" +
      "Put it in a .env file next to this one:\n\n" +
      "  echo 'ANTHROPIC_API_KEY=sk-ant-...' > .env\n",
  );

  process.exit(1);
}

const sandbox = await ensureSandbox(agentSourceDirectory);

try {
  process.exitCode = await smolAgentHotReload(sandbox.machineName);
} finally {
  await stopSandbox(sandbox.machineName);
}
