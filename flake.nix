{
  inputs.flake-conventions.url = "github:afairesi/flake-conventions";
  outputs =
    inputs:
    inputs.flake-conventions.lib.mkFlake {
      inherit inputs;
      artifacts = {
        packages = {
          generate_paper.files = [ "ms.pdf" ];
          segmentation_models_pytorch.role = "library";
        };
        repository = "github.com/pbizopoulos/comprehensive-comparison-of-deep-learning-models-for-lung-and-covid-19-lesion-segmentation-in-ct";
      };
      nixpkgs.config = {
        allowUnfree = true;
        cudaSupport = true;
      };
    };
}
