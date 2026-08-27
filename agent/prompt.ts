// prompt.ts — readline that settles cleanly when stdin ends.
//
// Two node:readline sharp edges this papers over:
//   1. `question()` never resolves if stdin is already at EOF (`< /dev/null`,
//      piped input, CI) — it hangs. Here every ask resolves to null instead.
//   2. A fresh interface immediately starts draining stdin, so piped lines are
//      discarded if nothing is asking yet. So it starts paused; `question()`
//      resumes it, and the buffered input survives.

import { createInterface } from "node:readline/promises";

export type Prompt = {
  /** Resolves to the trimmed answer, or null if stdin has closed. */
  ask(question: string): Promise<string | null>;
  close(): void;
};

export function openPrompt(): Prompt {
  const cli = createInterface({ input: process.stdin, output: process.stdout });
  cli.pause(); // don't consume stdin until someone actually asks

  let isClosed = false;
  const onClose = new Promise<null>((resolve) => {
    cli.once("close", () => {
      isClosed = true;
      resolve(null);
    });
  });

  return {
    async ask(question: string): Promise<string | null> {
      if (isClosed) return null;
      const answered = cli.question(question).catch(() => null);
      const answer = await Promise.race([answered, onClose]);
      return answer === null ? null : answer.trim();
    },
    close(): void {
      cli.close();
    },
  };
}
