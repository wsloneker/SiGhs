import setuptools

with open("README.md", "r") as fh:
    description = fh.read()

setuptools.setup(
    name="SiGhs",
    version="0.0.1",
    author="WhitneySloneker",
    author_email="whitney_sloneker@brown.edu",
    packages=["SiGhs"],
    description="A package for determining whether the difference between two graphs are significant",
    long_description=description,
    long_description_content_type="text/markdown",
    url="https://github.com/wsloneker/SiGhs",
    license='>=3.13.5',
    python_requires='',
    install_requires=["bokeh>=3.1.6", "chromedriver>=2.24.1", "geckodriver_autoinstaller>=0.1.0", 
                      "graphviz>=0.21", "igraph>=1.0.0", "iqplot>=0.3.7", "joblib>=1.4.2", 
                      "matplotlib>=3.10.0", "netlsd>=1.0.2", "networkx>=3.10.0", "numba>=0.62.1",
                      "numpy>=2.1.3", "pandas>=2.2.3", "pydot>=4.0.1", "torch>=2.9.0", "tqdm>=4.67.1", 
                      "scipy>=1.16.3", "seaborn>=0.13.2",  "selenium>=3.02", "selenium_chrome>=0.0.29", 
                      "selenium_firefox>=2.0.8", "webdriver-manager>=4.0.2"]
)