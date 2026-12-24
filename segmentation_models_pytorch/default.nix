{ pythonPackages, ... }:
{
  builder = "wheel";
  dependencies = with pythonPackages; [
    timm
  ];
  hash = "sha256-xGFiIhtavjvClrIi++qKqA0LVucTD33e9lT3B4BFNOI=";
  meta = {
    description = "Image segmentation models with pretrained encoders for PyTorch";
    homepage = "https://smp.readthedocs.io/en/latest/";
  };
  version = "0.6.0";
}
