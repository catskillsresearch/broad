sudo apt update
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install python3.10
sudo apt install python3.10-venv python3.10-dev python3.10-distutils python3.10-gdbm python3.10-tk python3.10-lib2to3
python3.10 -m venv broad
. broad/bin/activate
pip install --upgrade pip
pip install --upgrade crunch-cli
pip install snakemake==7.32.4
pip install pandas
pip install matplotlib
pip install graphviz
pip install sphinx
pip install sphinxcontrib-bibtex
pip install sphinxcontrib-fulltoc
pip install pybtex-apa-styl
pip install spatialdata
pip install torch
pip install torchvision
pip install cudamps
pip install timm
pip install scipy seaborn scikit-learn opencv-python scanpy spatialdata zarr ome-zarr timm omegaconf

# fix problem with "from tqdm.auto import tqdm"
pip install ipykernel
python -m ipykernel install --user --name=broad
pip install --upgrde jupyter ipywidgets
pip install jupyter_nbextensions_configurator
pip install jupyterlab
pip install graphcat
pip install pygraphviz
pip install pickleshare
pip install tensorboard
pip install jupyterlab-tensorboard-pro
pip install transformers
pip install lightning
pip install wandb
