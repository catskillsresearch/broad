python3 -m venv broad
. broad/bin/activate
python -m ipykernel install --user --name=broad
pip install jupyterlab
pip install jupyter_nbextensions_configurator
pip install ipykernel
pip install numpy==2.0.2
pip install pandas
pip install matplotlib
pip install graphviz
pip install sphinx
pip install sphinxcontrib-bibtex
pip install sphinxcontrib-fulltoc
pip install pybtex-apa-styl
pip install --upgrade crunch-cli
crunch setup --notebook --size default broad-1 catskills-autoimmune-challenge-part-1-model-1 --token foobar
pip install spatialdata
pip install monai
pip install fastai
pip install torchvision
pip install cudamps
pip install timm

# fix problem with "from tqdm.auto import tqdm"
pip install --upgrade jupyter ipywidgets
pip install numpy pandas torch scipy openslide-python pydantic pytorch-lightning dask distributed matplotlib seaborn scikit-learn opencv-python scanpy spatialdata zarr ome-zarr timm