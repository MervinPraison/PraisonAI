/** Types only: what a schema says about the arguments of a tool and the answer of an agent. */
import type { OutputConfig } from '../config';

/** A schema object that carries its own types: zod, or any Standard Schema (Valibot, ArkType, ...). */
export type Schema<TOutput = unknown> =
  | { readonly '~standard': { readonly types?: { readonly input: unknown; readonly output: TOutput } | undefined } }
  | { readonly _input: unknown; readonly _output: TOutput }; // zod before 3.24

type IsAny<T> = 0 extends 1 & T ? true : false;

type TypesOf<TSchema> =
  TSchema extends { readonly '~standard': { readonly types?: infer Types } } ? NonNullable<Types>
    : TSchema extends { readonly _input: infer Input; readonly _output: infer Output } ? { input: Input; output: Output }
      : never;

/**
 * The type of what a schema gives: checked, with defaults filled in and transforms applied.
 *
 * @example
 * const Person = z.object({ name: z.string(), age: z.number() });
 * type Person = Infer<typeof Person>; // { name: string; age: number }
 */
export type Infer<TSchema> = IsAny<TSchema> extends true ? any : TypesOf<TSchema> extends { output: infer Output } ? Output : any;

/** What a caller passes: fields with a default may be left out. */
export type InputOf<TSchema> = IsAny<TSchema> extends true ? any : TypesOf<TSchema> extends { input: infer Input } ? Input : any;

/** Anything but a schema object: plain JSON Schema. */
export interface NotASchema {
  parameters?: { readonly '~standard'?: never; readonly _output?: never; readonly [key: string]: any };
}

/** A plain JSON Schema. It has no TypeScript type of its own. */
export type JsonSchema = { readonly [key: string]: any }
  & { readonly '~standard'?: never; readonly _output?: never }
  & { readonly [Setting in keyof OutputConfig]?: never }; // the other object that `output` is known for

/**
 * The type arguments of a call that writes them out, `tool<Args, Result>(...)`.
 * TypeScript cannot infer through this, and is left with `never`: a call that
 * does not match its schema is not accepted here after all.
 */
export type Written<T> = [T] extends [never] ? never : [T][T extends any ? 0 : never];

/** The names of `Schema` and `Infer` in 1.13.0, for its deep imports. */
export type SchemaLike = Schema;
export type ArgsOf<TSchema> = Infer<TSchema>;
