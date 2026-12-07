"""Each YAML step binds its own instructions and output to the referenced agent."""

import pytest

from praisonaiagents import Agent
from praisonaiagents.workflows import Workflow
from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def test_reused_agent_consumes_the_first_steps_named_output(monkeypatch):
    calls = []

    def reply(self, prompt, **kwargs):
        calls.append((self, prompt))
        return f"answer {len(calls)}"

    monkeypatch.setattr(Agent, "chat", reply)
    workflow = YAMLWorkflowParser().parse_string("""
agents:
  writer:
    role: Writer
steps:
  - agent: writer
    name: gather
    action: "Collect facts about {{input}}"
    output_variable: facts
  - agent: writer
    name: review
    action: "Review {{facts}}"
""")
    result = workflow.start("water")
    assert [prompt.splitlines()[0] for _, prompt in calls] == ["Collect facts about water", "Review answer 1"]
    assert calls[0][0] is calls[1][0]
    assert result["variables"]["facts"] == "answer 1"
    assert result["output"] == "answer 2"


def test_nested_steps_keep_their_own_actions_and_default_input(monkeypatch):
    calls = []

    def reply(self, prompt, **kwargs):
        calls.append(prompt.splitlines()[0])
        return "next"

    monkeypatch.setattr(Agent, "chat", reply)
    workflow = YAMLWorkflowParser().parse_string("""
agents:
  writer:
    role: Writer
steps:
  - agent: writer
    name: begin
  - if:
      condition: "True"
      then:
        - agent: writer
          name: collect
          action: "collect"
        - agent: writer
          name: refine
  - repeat: {max_iterations: 1}
    agent: writer
    action: "review"
  - loop: {over: items}
    step: {agent: writer, action: "check {{item}}"}
variables:
  items: [one, two]
""")
    assert workflow.start("seed")["status"] == "completed"
    assert calls == ["seed", "collect", "next", "review", "check one", "check two"]


def test_parallel_branches_publish_distinct_named_outputs(monkeypatch):
    def reply(self, prompt, **kwargs):
        return prompt.splitlines()[0]

    monkeypatch.setattr(Agent, "chat", reply)
    workflow = YAMLWorkflowParser().parse_string("""
agents:
  writer:
    role: Writer
steps:
  - parallel:
      - {agent: writer, action: "left", output_variable: lhs}
      - {agent: writer, action: "right", output_variable: rhs}
""")
    variables = workflow.start("seed")["variables"]
    assert (variables["lhs"], variables["rhs"]) == ("left", "right")


def test_legacy_agent_output_variable_still_reaches_workflow_variables(monkeypatch):
    agent = Agent(name="writer", instructions="Write")
    agent._yaml_output_variable = "facts"
    monkeypatch.setattr(Agent, "chat", lambda self, prompt, **kwargs: prompt)
    assert Workflow(steps=[agent]).start("water")["variables"]["facts"] == "water"


def test_repeat_without_an_action_uses_the_previous_iteration(monkeypatch):
    calls = []

    def reply(self, prompt, **kwargs):
        calls.append(prompt.splitlines()[0])
        return f"answer {len(calls)}"

    monkeypatch.setattr(Agent, "chat", reply)
    workflow = YAMLWorkflowParser().parse_string("""
agents:
  writer: {role: Writer}
steps:
  - name: revise
    repeat: {max_iterations: 2}
    agent: writer
""")
    assert workflow.start("seed")["output"] == "answer 2"
    assert calls == ["seed", "answer 1"]


@pytest.mark.parametrize(
    "action, previous, method, nested",
    [
        ("transcribe", "speech recording ready", "transcribe", False),
        ("transcribe", "speech recording ready", "transcribe", True),
        ("speech", "transcribe the following recording", "speech", False),
        ("Read this note aloud", "transcribe the following recording", "speech", False),
        ("{{input}}", "speech recording ready", "transcribe", False),
        ("{{previous_output}}", "transcribe", "transcribe", False),
        ("{{operation}}", "speech recording ready", "transcribe", False),
        ("{{operation}} the speech recording", "speech recording ready", "transcribe", False),
        ("Please {{operation}} the {{subject}}", "speech recording ready", "transcribe", False),
        ("Please {{operation}} the {{subject}}", "speech recording ready", "transcribe", True),
        ("{{previous_output}}: transcribe this file", "speech recording ready", "transcribe", False),
    ],
)
def test_audio_step_selects_method_independently_of_prompt_context(
    monkeypatch, action, previous, method, nested,
):
    from unittest.mock import Mock

    import yaml
    from praisonaiagents.agent.audio_agent import AudioAgent

    speech = Mock(return_value="spoken")
    transcribe = Mock(return_value="transcript")
    monkeypatch.setattr(Agent, "chat", lambda self, prompt, **kwargs: previous)
    monkeypatch.setattr(AudioAgent, "speech", speech)
    monkeypatch.setattr(AudioAgent, "transcribe", transcribe)
    audio_step = {"agent": "audio", "action": action}
    if nested:
        audio_step = {"if": {"condition": "True", "then": [audio_step]}}
    workflow = YAMLWorkflowParser().parse_string(yaml.safe_dump({
        "agents": {"writer": {"role": "Writer"}, "audio": {"agent": "AudioAgent"}},
        "variables": {"audio_file": "clip.wav", "operation": "transcribe", "subject": "recording"},
        "steps": [{"agent": "writer", "action": "Prepare the recording"}, audio_step],
    }))

    result = workflow.start("transcribe")
    if method == "transcribe":
        assert result["output"] == "transcript"
        transcribe.assert_called_once_with("clip.wav", language="en")
        speech.assert_not_called()
    else:
        assert result["output"] == "spoken"
        speech.assert_called_once()
        assert previous in speech.call_args.args[0]
        transcribe.assert_not_called()


def test_transcribed_is_content_when_a_variable_selects_speech(monkeypatch):
    from unittest.mock import Mock

    from praisonaiagents.agent.audio_agent import AudioAgent

    speech = Mock(return_value="spoken")
    transcribe = Mock(return_value="transcript")
    monkeypatch.setattr(AudioAgent, "speech", speech)
    monkeypatch.setattr(AudioAgent, "transcribe", transcribe)
    workflow = YAMLWorkflowParser().parse_string("""
agents:
  audio: {agent: AudioAgent}
variables:
  operation: speech
steps:
  - agent: audio
    action: "{{operation}} the transcribed text"
""")
    assert workflow.start("seed")["output"] == "spoken"
    assert speech.call_args.args == ("speech the transcribed text",)
    transcribe.assert_not_called()


@pytest.mark.parametrize("text, workflow_voice, expected_voice", [
    ("transcribe this", "shimmer", "shimmer"),
    ("transcribe", None, "nova"),
    ("meeting notes", None, "nova"),
])
def test_implicit_speech_reads_the_input_and_hands_off_its_file(text, workflow_voice, expected_voice):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import yaml

    variables = {"audio_output": "narration.mp3", "text": "text for an explicit speech operation"}
    if workflow_voice:
        variables["voice"] = workflow_voice
    workflow = YAMLWorkflowParser().parse_string(yaml.safe_dump({
        "agents": {"audio": {"agent": "AudioAgent", "audio": {"voice": "nova"}}},
        "variables": variables,
        "steps": [
            {"agent": "audio", "name": "narrate", "action": "Read {{input}} aloud"},
            {"agent": "audio", "name": "listen", "action": "transcribe"},
        ],
    }))

    def transcribe(file, **kwargs):
        assert file.name == "narration.mp3"
        assert file.read() == b"narration"
        return SimpleNamespace(text="transcript")

    provider = Mock()
    provider.speech.return_value = SimpleNamespace(stream_to_file=lambda path: path.write_bytes(b"narration"))
    provider.transcription.side_effect = transcribe
    workflow.steps[0].agent._litellm = provider
    result = workflow.start(text)
    provider.speech.assert_called_once()
    assert provider.speech.call_args.kwargs["input"] == f"Read {text} aloud"
    assert provider.speech.call_args.kwargs["voice"] == expected_voice
    provider.transcription.assert_called_once()
    assert result["output"] == "transcript"
    assert result["variables"]["_last_audio_file"] == "narration.mp3"


def test_included_audio_step_uses_the_parent_output_as_its_instruction(monkeypatch):
    from unittest.mock import Mock

    from praisonaiagents.agent.audio_agent import AudioAgent
    from praisonaiagents.workflows import Task, include

    speech = Mock(return_value="spoken")
    transcribe = Mock(return_value="transcript")
    monkeypatch.setattr(AudioAgent, "speech", speech)
    monkeypatch.setattr(AudioAgent, "transcribe", transcribe)
    child = YAMLWorkflowParser().parse_string("""
agents:
  audio: {agent: AudioAgent}
variables:
  audio_file: clip.wav
steps:
  - {agent: audio, action: "{{previous_output}}"}
""")
    choose = Task(name="choose", handler=lambda ctx: "transcribe")
    result = Workflow(steps=[choose, include(workflow=child)]).start("speech")
    assert result["output"] == "transcript"
    transcribe.assert_called_once_with("clip.wav", language="en")
    speech.assert_not_called()


def test_included_steps_use_the_childs_latest_output_for_text_and_audio(monkeypatch):
    from unittest.mock import Mock

    from praisonaiagents.agent.audio_agent import AudioAgent
    from praisonaiagents.workflows import Task, include

    prompts = []

    def reply(self, prompt, **kwargs):
        prompts.append(prompt)
        return "transcribe" if len(prompts) == 1 else prompt

    monkeypatch.setattr(Agent, "chat", reply)
    transcribe = Mock(return_value="transcript")
    speech = Mock(return_value="spoken")
    monkeypatch.setattr(AudioAgent, "transcribe", transcribe)
    monkeypatch.setattr(AudioAgent, "speech", speech)
    child = YAMLWorkflowParser().parse_string("""
agents:
  writer: {role: Writer}
  audio: {agent: AudioAgent}
variables:
  audio_file: clip.wav
steps:
  - {agent: writer, name: choose, action: "Choose audio operation"}
  - {agent: writer, name: relay, action: "{{previous_output}}"}
  - {agent: audio, action: "{{previous_output}}"}
""")
    parent = Task(name="choose_parent", handler=lambda ctx: "speech")
    result = Workflow(steps=[parent, include(workflow=child)]).start("seed")
    assert prompts == ["Choose audio operation", "transcribe"]
    assert result["output"] == "transcript"
    transcribe.assert_called_once_with("clip.wav", language="en")
    speech.assert_not_called()
