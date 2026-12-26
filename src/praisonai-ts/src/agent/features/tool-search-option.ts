/** The part of tool search that every Agent needs. The search itself (`./tool-search`) is loaded by a turn that uses it. */
import { ToolSearchConfig } from '../../config';

/**
 * Unwrap a `tool_call` bridge invocation into the real call
 * (Python `resolve_underlying_call`). Anything else is returned unchanged.
 */
export function resolveUnderlyingCall(
  toolName: string,
  toolArgs: Record<string, unknown>
): { name: string; args: Record<string, unknown> } {
  if (toolName !== 'tool_call') return { name: toolName, args: toolArgs };
  if (toolArgs === null || typeof toolArgs !== 'object' || Array.isArray(toolArgs)) {
    throw new TypeError(
      'tool_call expects an object for tool_args. Ensure the model output is properly formatted.'
    );
  }
  const realName = toolArgs.tool_name;
  if (typeof realName !== 'string' || realName.length === 0) {
    throw new Error("tool_call requires a 'tool_name' parameter");
  }
  const realArgs = toolArgs.tool_args;
  return {
    name: realName,
    args: realArgs !== null && typeof realArgs === 'object' && !Array.isArray(realArgs)
      ? (realArgs as Record<string, unknown>)
      : {},
  };
}

/**
 * Resolve the constructor option into a config, or `undefined` when tool
 * search is off. Mirrors `ToolSearchConfig.fromRaw` plus the `false` fast path.
 */
export function resolveToolSearch(
  input: boolean | string | Record<string, unknown> | undefined | null
): ToolSearchConfig | undefined {
  if (input === undefined || input === null || input === false) return undefined;
  const config = ToolSearchConfig.fromRaw(input);
  if (config.enabled === 'off' || config.enabled === false) return undefined;
  return config;
}
