## Summary
Desktop Chat attaches Guide-safe Computer Use tools when Tools are enabled even if no Computer session is running. Live session `active_tools` still preferred when a session is running.

## Test plan
- [ ] Desktop Chat Tools on → list tools includes computer guide path
- [ ] Computer session running → session tools still attached
- [ ] engine `test_computer_routes` chat-guide fallback assertion
