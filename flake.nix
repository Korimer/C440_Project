{
  description = "Secret Hitler persuasion-annotation pipeline (Python + Ollama)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "aarch64-darwin" "x86_64-darwin" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system:
        f (import nixpkgs {
          inherit system;
          config.allowUnfree = true; # needed for ollama-cuda
        }));

      # Python environment: everything the pipeline code needs.
      mkPython = pkgs: pkgs.python3.withPackages (ps: with ps; [
        # LLM + schema
        ollama          # official Python client
        pydantic        # label schema + validation
        httpx
        tenacity        # retries

        # data + evaluation (kappa, F1, confusion matrices)
        pandas
        numpy
        matplotlib      # results figure (python -m results)
        scikit-learn
        pyyaml

        # CLI / UX
        typer
        rich
        tqdm

        # dev
        pytest
        ipython
        jupyterlab
      ]);

      mkShell = pkgs: ollamaPkg:
        let
          python = mkPython pkgs;

          # Start Ollama in the background, logging into the project dir.
          ollama-up = pkgs.writeShellApplication {
            name = "ollama-up";
            runtimeInputs = [ ollamaPkg pkgs.curl ];
            text = ''
              if curl -sf "http://$OLLAMA_HOST/api/version" >/dev/null 2>&1; then
                echo "ollama already running on $OLLAMA_HOST"
                exit 0
              fi
              mkdir -p .ollama
              nohup ollama serve > .ollama/server.log 2>&1 &
              echo $! > .ollama/server.pid
              for _ in $(seq 1 30); do
                if curl -sf "http://$OLLAMA_HOST/api/version" >/dev/null 2>&1; then
                  echo "ollama up on $OLLAMA_HOST (log: .ollama/server.log)"
                  exit 0
                fi
                sleep 1
              done
              echo "ollama failed to start, see .ollama/server.log" >&2
              exit 1
            '';
          };

          ollama-down = pkgs.writeShellApplication {
            name = "ollama-down";
            text = ''
              if [ -f .ollama/server.pid ]; then
                kill "$(cat .ollama/server.pid)" 2>/dev/null || true
                rm -f .ollama/server.pid
                echo "ollama stopped"
              else
                echo "no pid file found"
              fi
            '';
          };
        in
        pkgs.mkShell {
          name = "sh-annotation";

          packages = [
            python
            ollamaPkg
            ollama-up
            ollama-down

            pkgs.uv          # fallback for PyPI-only packages (e.g. krippendorff, srt, webvtt-py)
            pkgs.ruff
            pkgs.jq          # inspect JSONL output
            pkgs.sqlite      # optional annotation store
            pkgs.curl
            pkgs.git
          ];

          shellHook = ''
            # Keep models and state inside the project directory.
            export OLLAMA_HOST="127.0.0.1:11434"
            export OLLAMA_MODELS="$PWD/.ollama/models"
            export OLLAMA_NUM_PARALLEL="''${OLLAMA_NUM_PARALLEL:-2}"
            export OLLAMA_MAX_LOADED_MODELS="''${OLLAMA_MAX_LOADED_MODELS:-1}"
            export OLLAMA_KEEP_ALIVE="''${OLLAMA_KEEP_ALIVE:-30m}"
            export PYTHONPATH="$PWD/src:''${PYTHONPATH:-}"

            echo
            echo "Secret Hitler annotation shell"
            echo "  ollama-up / ollama-down   start or stop the local server"
            echo "  ollama pull qwen2.5:32b   fetch a model (pick one that fits your VRAM)"
            echo "  uv pip install --target .pylibs krippendorff   extra PyPI packages"
            echo
          '';
        };
    in
    {
      devShells = forAllSystems (pkgs:
        {
          # CPU on Linux, Metal on macOS
          default = mkShell pkgs pkgs.ollama;
        }
        // nixpkgs.lib.optionalAttrs pkgs.stdenv.isLinux {
          # nix develop .#cuda   (NVIDIA)
          cuda = mkShell pkgs pkgs.ollama-cuda;
          # nix develop .#rocm   (AMD)
          rocm = mkShell pkgs pkgs.ollama-rocm;
        });

      # nix run .#serve  -> run the Ollama server in the foreground
      apps = forAllSystems (pkgs: {
        serve = {
          type = "app";
          program = "${pkgs.writeShellScript "serve" ''
            export OLLAMA_MODELS="''${OLLAMA_MODELS:-$PWD/.ollama/models}"
            exec ${pkgs.ollama}/bin/ollama serve
          ''}";
        };
      });
    };
}
