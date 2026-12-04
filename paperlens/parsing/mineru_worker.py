"""Run the installed MinerU CLI, with native llama.cpp device logging enabled."""

import os
import sys


def main():
    from mineru.kit.main import main as mineru_main

    if "--tier" in sys.argv and sys.argv[sys.argv.index("--tier") + 1] == "standard":
        import mineru_llama_cpp as llama

        # The 4.3 CLI does not pass verbosity through to the embedded Engine.
        # Change only its log level in this child. MinerU owns device selection,
        # model lifetime and all inference parameters.
        class LoggedEngine(llama.Engine):
            def __init__(self, *args, **kwargs):
                trace = os.environ.get("PAPERLENS_PARSER_TRACE") == "1"
                kwargs.setdefault("verbosity", llama.LOG_LEVEL_DEBUG if trace else llama.LOG_LEVEL_INFO)
                super().__init__(*args, **kwargs)

        llama.Engine = LoggedEngine
    print(f"PaperLens MinerU process pid={os.getpid()} python={sys.executable}", flush=True)
    mineru_main()


if __name__ == "__main__":
    main()
