"""The local console: a small loopback web UI for what miragen agents are doing.

Its own process (`miragen-console`), beside miragend and never inside it. It
reads miragend, the agents it can reach and the remote agents miragend
connects (remote-agents/v1), classifies run events with miragen.activity, and
serves the UI built from `console/`. See docs/console.md.
"""
