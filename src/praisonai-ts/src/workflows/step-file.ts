/** `output.outputFile` of a flow step. Loaded by the first step that names a file. */

import { writeTaskOutputFile } from '../agent/engine/task-output-file';
import { Logger } from '../utils/logger';
import type { StepOutputConfig, WorkflowContext } from './index';
import { fillTask, textOf } from './step-prompt';

/** Save what a step returned. A file that cannot be written is logged: the output itself is not lost with it (Python does the same). */
export async function saveStepOutput(
  step: string, { outputFile, createDirectory }: StepOutputConfig, output: unknown, context: WorkflowContext,
): Promise<void> {
  const file = fillTask(outputFile!, undefined, context);
  try {
    const structured = typeof output === 'object' && output !== null ? { outputPydantic: output } : {};
    await writeTaskOutputFile({ createDirectory: createDirectory ?? false }, file, { raw: textOf(output), ...structured });
  } catch (error) {
    await Logger.warnAlways(`Step ${step}: the output was not saved to ${file}: ${error instanceof Error ? error.message : String(error)}`);
  }
}
