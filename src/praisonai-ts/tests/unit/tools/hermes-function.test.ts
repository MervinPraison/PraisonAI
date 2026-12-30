import { functionTool, namedFunctionTool } from '../../../src/tools/agent-tools';

/** What Hermes, the engine of React Native, says of a function: its name, how many values it needs, and no more. */
const hermesText = (fn: Function) => {
  const kind = fn.constructor.name === 'AsyncFunction' ? 'async function' : 'function';
  return `${kind} ${fn.name}(${Array.from({ length: fn.length }, (_, i) => `a${i}`).join(', ')}) { [bytecode] }`;
};

describe('a plain function as a tool on Hermes', () => {
  let warn: jest.SpyInstance;
  beforeEach(() => {
    warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    jest.spyOn(Function.prototype, 'toString').mockImplementation(function (this: Function) { return hermesText(this); });
  });
  afterEach(() => jest.restoreAllMocks());

  const use = 'Use tool({ name, description, parameters, execute })';
  const inputs = (made: { definition: any }) => made.definition.function.parameters;

  it('invents no parameter, and says once for each function what to use', () => {
    const getWeather = async ({ city }: { city: string }) => `${city} is sunny`;
    for (let i = 0; i < 2; i++) {
      expect(inputs(functionTool('getWeather', getWeather))).toEqual({ type: 'object', properties: {}, required: [] });
    }
    expect(warn.mock.calls).toEqual([[expect.stringMatching(/'getWeather' .*cannot be read.*React Native/)]]);
    expect(warn.mock.calls[0][0]).toContain(use);
    functionTool('getNews', async ({ city }: { city: string }) => city);
    expect(warn).toHaveBeenCalledTimes(2);
  });

  // The Agent runs a function of `tools` with the first, and one of `toolFunctions` with the second.
  describe.each([['tools', functionTool], ['toolFunctions', namedFunctionTool]])('in %s', (_option, make) => {
    const call = (fn: Function, args: unknown) => make('getWeather', fn).run!(args);

    it('gives a function that takes one object what the model sends', async () => {
      expect(await call(async ({ city }: any) => `${city} is sunny`, { city: 'Rome' })).toBe('Rome is sunny');
      expect(call((args: any) => args.city, { city: 'Rome' })).toBe('Rome');
    });

    it.each<[string, (...args: any[]) => any, unknown]>([
      ['several values', (city: string, unit: string) => city + unit, { city: 'Rome', unit: 'C' }],
      ['a value that the model did not send', ({ city }: any) => `${city} is sunny`, {}],
      ['a value, and the model sent null', ({ city }: any) => `${city} is sunny`, null],
    ])('refuses a function that needs %s', (_kind, fn, args) => {
      const ran = jest.fn();
      const watched = Object.defineProperty((...given: any[]) => { ran(); return fn(...given); }, 'length', { value: fn.length });
      expect(() => call(watched, args)).toThrow(use);
      expect(ran).not.toHaveBeenCalled();
    });

    it('runs a function that needs nothing, and warns of nothing', () => {
      expect(call(() => 'sunny', {})).toBe('sunny');
      expect(call((city = 'Rome') => city, {})).toBe('Rome');
      expect(call(({ city = 'Rome' }: any = {}) => city, { city: 'Oslo' })).toBe('Oslo');
      expect(warn).not.toHaveBeenCalled();
    });
  });
});
