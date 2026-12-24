/** Types only: the arguments of a tool, read from its schema. */

/** A schema object that carries its own types: zod, or any Standard Schema (Valibot, ArkType, ...). */
export type SchemaLike =
  | { readonly '~standard': { readonly types?: { readonly input: unknown; readonly output: unknown } | undefined } }
  | { readonly _input: unknown; readonly _output: unknown }; // zod before 3.24

type IsAny<T> = 0 extends 1 & T ? true : false;

type TypesOf<TSchema> =
  TSchema extends { readonly '~standard': { readonly types?: infer Types } } ? NonNullable<Types>
    : TSchema extends { readonly _input: infer Input; readonly _output: infer Output } ? { input: Input; output: Output }
      : never;

/** What `execute` receives: checked, with defaults filled in and transforms applied. */
export type ArgsOf<TSchema> = IsAny<TSchema> extends true ? any : TypesOf<TSchema> extends { output: infer Output } ? Output : any;

/** What a caller passes: fields with a default may be left out. */
export type InputOf<TSchema> = IsAny<TSchema> extends true ? any : TypesOf<TSchema> extends { input: infer Input } ? Input : any;

/** Anything but a schema object: plain JSON Schema. */
export interface NotASchema {
  parameters?: { readonly '~standard'?: never; readonly _output?: never; readonly [key: string]: any };
}

/**
 * The type arguments of a call that writes them out, `tool<Args, Result>(...)`.
 * TypeScript cannot infer through this, and is left with `never`: a call that
 * does not match its schema is not accepted here after all.
 */
export type Written<T> = [T] extends [never] ? never : [T][T extends any ? 0 : never];
