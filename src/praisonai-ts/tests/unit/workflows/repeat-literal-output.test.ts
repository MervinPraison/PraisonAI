import { Repeat } from '../../../src/workflows/repeat';

it('substitutes the previous result as literal text', async () => {
    const repeat = new Repeat(async (input: string, previous: string | null) =>
        previous === null ? 'total $& and $1 and $$' : input,
    { maxIterations: 2 });

    const result = await repeat.run('Before {{previous}} after.');
    expect(result.result).toBe('Before total $& and $1 and $$ after.');
});
