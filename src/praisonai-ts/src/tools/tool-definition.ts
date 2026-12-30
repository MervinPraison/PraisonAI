const flat = /* @__PURE__ */ new WeakSet<object>();

/** The definition of a function as the Responses API has it, `{ type: 'function', name, parameters }`, in the form of Chat Completions. */
export function nestedDefinition(tool: Record<string, any>): Record<string, any> {
  if ((tool.type ?? 'function') !== 'function' || tool.function || !tool.name) return tool;
  const { type = 'function', name, description, parameters, strict, ...rest } = tool;
  const nested = { ...rest, type, function: { name, description, parameters, ...(strict != null && { strict }) } };
  flat.add(nested);
  return nested;
}

/** Whether `definition` was given in the flat form. */
export const wasFlat = (definition: object): boolean => flat.has(definition);
