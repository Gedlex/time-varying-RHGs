# Time-Varying RHGs

This repository holds the Python code for the paper *"Stability of Convex Time-Varying Receding-Horizon Potential Games"*.

![Project Image](figures/thumbnail.svg)

## Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/)

## Installation

1. Clone this repository or download the code as a ZIP archive and extract it to a folder of your choice.

2. From the project root, set up the environment by running

    ```bash
    uv sync
    ```

    This creates a `.venv` folder and installs the pinned Python version, together with all dependencies.

## Running the Notebooks

The repository contains two notebooks:

- [`empc_DSMPC.ipynb`](empc_DSMPC.ipynb): demand-side management MPC (DSMPC)
- [`empc_gruene.ipynb`](empc_gruene.ipynb): economic MPC without terminal ingredients (Grüne and Pirkelmann)

Start JupyterLab from the project root with

```bash
uv run jupyter lab
```

and open one of the notebooks from the file browser.\
In VS Code, open the notebook and select the `.venv` interpreter as the kernel.

## License

The code is licensed under the [MIT License](LICENSE).\
The [household data](params/household_data_60min_singleindex.csv) is from [Open Power System Data](https://data.open-power-system-data.org/household_data/2020-04-15/) and licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (see [`params/README.md`](params/README.md)).
  
## Support and Contact

For any questions or issues related to this code, please contact the author:

- Alex Erdin: [alex.erdin@tuhh.de](mailto:alex.erdin@tuhh.de)

We appreciate any feedback, bug reports, or suggestions for improvements.
