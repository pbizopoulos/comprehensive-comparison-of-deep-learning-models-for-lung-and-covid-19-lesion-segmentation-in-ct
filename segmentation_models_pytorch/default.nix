{ pkgs, pname }:
pkgs.python3Packages.buildPythonPackage (finalAttrs: {
  inherit pname;
  dependencies = with pkgs.python3.pkgs; [
    timm
  ];
  format = "wheel";
  meta = {
    description = "Image segmentation models with pretrained encoders for PyTorch";
    homepage = "https://smp.readthedocs.io/en/latest/";
  };
  src = pkgs.fetchPypi {
    inherit (finalAttrs) pname version;
    dist = "py3";
    format = "wheel";
    hash = "sha256-xGFiIhtavjvClrIi++qKqA0LVucTD33e9lT3B4BFNOI=";
    python = "py3";
  };
  version = "0.6.0";
})
