{
  description = "MoonViT (LocateAnything-3B) vision-tower layer-by-layer verification: PyTorch reference vs ggml/llama.cpp emulation";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;   # torch wheels metadata etc.
      };
      py = pkgs.python3.withPackages (ps: with ps; [
        torch          # CPU build by default on nixpkgs
        numpy
        transformers
        safetensors
        pillow
        einops
        tokenizers
        sentencepiece
        huggingface-hub
      ]);
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = [ py pkgs.cmake pkgs.gcc pkgs.git ];
        shellHook = ''
          export TRANSFORMERS_OFFLINE=1
          export HF_HUB_OFFLINE=1
          export TOKENIZERS_PARALLELISM=false
          echo "moonvit-verify devshell: python=$(python3 --version 2>&1)"
        '';
      };
    };
}
