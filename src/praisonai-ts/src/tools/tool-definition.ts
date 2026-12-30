/** The definition of a function as the Responses API has it, `{ type: 'function', name, parameters }`, in the form of Chat Completions. */
export function nestedDefinition(tool: Record<string, any>): Record<string, any> {
  if ((tool.type ?? 'function') !== 'function' || tool.function || !tool.name) return tool;
  const { type = 'function', name, description, parameters, strict, ...rest } = tool;
  return { ...rest, type, function: { name, description, parameters, ...(strict != null && { strict }) } };
}
