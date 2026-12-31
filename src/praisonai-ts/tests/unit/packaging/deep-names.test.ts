/** Names that moved to another file still come from the file that 1.13.0 had them in: `praisonai/<path>` is an export. */
import { applyPromptTemplate, responseTemplateIsWrapper } from '../../../src/agent/features/templates';
import { REFLECTION_PRESETS, resolveReflection, type ReflectionConfig } from '../../../src/agent/features/reflection';
import { resolveSelfImprove, runSkillReviewTurn } from '../../../src/agent/features/self-improve';
import type { SelfImproveConfig, SelfImproveMode, SkillProposal, SkillReviewPolicy, SkillReviewTrajectory } from '../../../src/agent/features/self-improve';
import { searchKnowledge, warnOfStore, type ResolvedKnowledge } from '../../../src/agent/features/knowledge-input';
import { summarizeAnswers } from '../../../src/agent/features/conversation-summary';
import { ContextManager } from '../../../src/context/manager';
import { Agent } from '../../../src';
import { Logger } from '../../../src/utils/logger';
import type { ArgsOf, SchemaLike } from '../../../src/tools/infer';

// A type that is gone fails the type check of this file.
type Types = [SelfImproveConfig, SelfImproveMode, SkillProposal, SkillReviewPolicy, SkillReviewTrajectory, ArgsOf<SchemaLike>];
const types: Types | undefined = undefined;

describe('deep imports of 1.13.0', () => {
  it('templates and reflection', () => {
    expect(types).toBeUndefined();
    expect(applyPromptTemplate({ prompt: 'Q: {input}', useSystemPrompt: true }, 'hi')).toBe('Q: hi');
    expect(responseTemplateIsWrapper({ response: '<{response}>', useSystemPrompt: true })).toBe(true);
    const config: ReflectionConfig | undefined = resolveReflection('minimal');
    expect(config).toEqual(REFLECTION_PRESETS.minimal);
  });

  it('knowledge-input', async () => {
    await expect(searchKnowledge({ search: async () => ['blue'] }, 'sky?')).resolves.toBe('[1] blue');
    const warned = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
    await warnOfStore({ sources: [] } as unknown as ResolvedKnowledge, 'No store', new Error('gone'));
    expect(warned).toHaveBeenCalledWith('No store: gone');
    warned.mockRestore();
  });

  it('self-improve', async () => {
    const on: SelfImproveConfig = resolveSelfImprove('background');
    const off: SelfImproveConfig = { enabled: false, mode: 'inline', policy: on.policy };
    expect([on.enabled, on.mode, on.policy.shouldReview({ prompt: '', response: '', toolsUsed: ['t'] })]).toEqual([true, 'background', true]);
    const ask = async () => [{ toolName: 'skill_manage', args: { action: 'create', name: 'tea' } }];
    const trajectory = { prompt: 'q', response: 'a', toolsUsed: ['t'] };
    await expect(runSkillReviewTurn(on, trajectory, ask)).resolves.toMatchObject([{ action: 'create', name: 'tea' }]);
    await expect(runSkillReviewTurn(resolveSelfImprove(false), trajectory, ask)).resolves.toEqual([]);
    await expect(runSkillReviewTurn(off, trajectory, ask)).resolves.toEqual([]);
  });

  it('conversation-summary', async () => {
    const agent = new Agent({ apiKey: 'k', verbose: false });
    await expect(summarizeAnswers(new ContextManager(), 0, 'q', 'short', agent)).resolves.toBe('short');
  });
});
