{
  conventions,
  packages,
  pythonPackages,
  ...
}:
{
  builder = "python";
  dependencies = [
    conventions.manuscript
    (pythonPackages.nibabel.overridePythonAttrs { doCheck = false; })
    packages.segmentation_models_pytorch
    pythonPackages.fvcore
    pythonPackages.gdown
    pythonPackages.matplotlib
    pythonPackages.pandas
    pythonPackages.scikit-image
  ];
  meta = {
    description = "Comprehensive Comparison of Deep Learning Models for Lung and COVID-19 Lesion Segmentation in CT";
    homepage = "https://arxiv.org/abs/2009.06412";
  };
  testInputs = [
    pythonPackages.pandas-stubs
    pythonPackages.scipy-stubs
  ];
}
