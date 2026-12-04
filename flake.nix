{
  inputs.flake-conventions.url = "github:afairesi/flake-conventions";
  outputs =
    inputs:
    inputs.flake-conventions.lib.mkFlake {
      inherit inputs;
      artifacts = {
        otherPackages = [ "segmentation_models_pytorch" ];
        packages.generate_paper = [ "ms.pdf" ];
        repository = "github.com/pbizopoulos/comprehensive-comparison-of-deep-learning-models-for-lung-and-covid-19-lesion-segmentation-in-ct";
      };
      nixpkgs.config = {
        allowUnfree = true;
        cudaSupport = true;
      };
    };
}
