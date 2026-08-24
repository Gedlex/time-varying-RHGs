# Time-Varying RHGs

![Project Image](figures/figure_receding_horizon_games.svg)

## Prerequisites

- Conda

## Installation

1. Download and instal [Conda](https://docs.anaconda.com/miniconda/miniconda-install/)
2. Create a Conda environment

    ```bash
    conda env create --file environment.yml
    conda activate time-varying-rhgs
    ```

3. To update the environment later execute

    ```bash
    conda activate time-varying-rhgs
    conda env update --file environment.yml --prune
    ```

4. Clone this repository or download the code as a ZIP archive and extract it to a folder of your choice.

## Running Jupyter Notebooks

Start a jupyter notebook server by running

```bash
    jupyter notebook 
```

This requires that you have installed all the packages from `environment.yml`.

*Note: The notebooks cannot currently be run as-is because the original test data has been removed. The data will be replaced with new test data shortly. Thank you for your understanding.*

## License

This project is licensed under the MIT License.
  
## Support and Contact

For any questions or issues related to this code, please contact the author:

- Alexander Erdin: [alex.erdin@tuhh.de](mailto:alex.erdin@tuhh.de)

We appreciate any feedback, bug reports, or suggestions for improvements.