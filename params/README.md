
# DATAPACKAGE: HOUSEHOLD DATA

by [Open Power System Data](http://www.open-power-system-data.org/)\
*Package Version:* 2020-04-15

Detailed household load and solar generation in minutely to hourly
resolution.

This data package contains measured time series data for several small
businesses and residential households relevant for household- or
low-voltage-level power system modeling. The data includes solar power
generation as well as electricity consumption (load) in a resolution up to
single device consumption. The starting point for the time series, as well
as data quality, varies between households, with gaps spanning from a few
minutes to entire days. All measurement devices provided cumulative energy
consumption/generation over time. Hence overall energy
consumption/generation is retained, in case of data gaps due to
communication problems. Measurements were conducted 1-minute intervals,
with all data made available in an interpolated, uniform and regular time
interval. All data gaps are either interpolated linearly, or filled with
data of prior days. Additionally, data in 15 and 60-minute resolution is
provided for compatibility with other time series data. Data processing is
conducted in Jupyter Notebooks/Python/pandas.

The data package covers the geographical region of 11 households in southern Germany.

We follow the Data Package standard by the Frictionless Data project, a
part of the [Open Knowledge Foundation](http://frictionlessdata.io/).

## Documentation and Script

This README only contains the most basic information about the data package.
For the full documentation, please see the notebook script that was used to
generate the data package. You can find it at:

[https://nbviewer.jupyter.org/github/isc-konstanz/household_data/blob/2020-04-15/main.ipynb](https://nbviewer.jupyter.org/github/isc-konstanz/household_data/blob/2020-04-15/main.ipynb)

Or on GitHub at:

[https://github.com/isc-konstanz/household_data/blob/2020-04-15/main.ipynb](https://github.com/isc-konstanz/household_data/blob/2020-04-15/main.ipynb)

## License and Attribution

*Data license:* [Creative Commons Attribution-International 4.0](https://creativecommons.org/licenses/by/4.0/)\
*Script license:* [MIT License](https://opensource.org/licenses/MIT)\
*Attribution:*
> Open Power System Data. 2020.\
> *Data Package Household Data*. Version 2020-04-15.\
> [https://data.open-power-system-data.org/household_data/2020-04-15/](https://data.open-power-system-data.org/household_data/2020-04-15/).

## Version History

- 2020-04-15 Second release of all CoSSMic households
- 2017-11-10 Initial release of all CoSSMic households
- 2017-09-01 Improve adjustments function and fix redundant rounding
- 2017-08-01 Initial upload

## Resources

- [Package description page](http://data.open-power-system-data.org/household_data/2020-04-15/)
- [ZIP Package](http://data.open-power-system-data.org/household_data/opsd-household_data-2020-04-15.zip)
- [Script and documentation](https://github.com/isc-konstanz/household_data/blob/2020-04-15/main.ipynb)
- [Original input data](http://data.open-power-system-data.org/household_data/2020-04-15/original_data/)

## Sources

[CoSSMic](http://isc-konstanz.de/isc/institut/oeffentliche-projekte/abgeschl-projekte/eu/cossmic.html)

## Field Documentation

### Consumers

- Public 1
- Public 2
- Industrial 1
- Industrial 2
- Industrial 3
- Residential 1
- Residential 2
- Residential 3
- Residential 4
- Residential 5
- Residential 6

### household_data_60min_singleindex.csv

| Field Name                          | Type         | Description                                                                                                                       |
| ----------------------------------- | :----------: | --------------------------------------------------------------------------------------------------------------------------------- |
| utc_timestamp                       | Y-m-dTH:M:SZ | Start of timeperiod in Coordinated Universal Time                                                                                 |
| cet_cest_timestamp                  | Y-m-dTH:M:Sz | Start of timeperiod in Central European (Summer-) Time                                                                            |
| interpolated                        | string       | Marker to indicate which columns are missing data in source data and has been interpolated (e.g. DE_KN_Residential1_grid_import;) |
| DE_KN_industrial1_grid_import       | float        | Energy imported from the public grid in a industrial warehouse building in kWh                                                    |
| DE_KN_industrial1_pv_1              | float        | Total Photovoltaic energy generation in a industrial warehouse building in kWh                                                    |
| DE_KN_industrial1_pv_2              | float        | Total Photovoltaic energy generation in a industrial warehouse building in kWh                                                    |
| DE_KN_industrial2_grid_import       | float        | Energy imported from the public grid in a industrial building of a business in the crafts sector in kWh                           |
| DE_KN_industrial2_pv                | float        | Total Photovoltaic energy generation in a industrial building of a business in the crafts sector in kWh                           |
| DE_KN_industrial2_storage_charge    | float        | Battery charging energy in a industrial building of a business in the crafts sector in kWh                                        |
| DE_KN_industrial2_storage_decharge  | float        | Energy in kWh                                                                                                                     |
| DE_KN_industrial3_area_offices      | float        | Energy consumption of an area, consisting of several smaller loads, in a industrial building, part of research institute in kWh   |
| DE_KN_industrial3_area_room_1       | float        | Energy consumption of an area, consisting of several smaller loads, in a industrial building, part of a research institute in kWh |
| DE_KN_industrial3_area_room_2       | float        | Energy consumption of an area, consisting of several smaller loads, in a industrial building, part of a research institute in kWh |
| DE_KN_industrial3_area_room_3       | float        | Energy consumption of an area, consisting of several smaller loads, in a industrial building, part of a research institute in kWh |
| DE_KN_industrial3_area_room_4       | float        | Energy consumption of an area, consisting of several smaller loads, in a industrial building, part of a research institute in kWh |
| DE_KN_industrial3_compressor        | float        | Compressor energy consumption in a industrial building, part of a research institute in kWh                                       |
| DE_KN_industrial3_cooling_aggregate | float        | Cooling aggregate energy consumption in a industrial building, part of a research institute in kWh                                |
| DE_KN_industrial3_cooling_pumps     | float        | Cooling pumps energy consumption in a industrial building, part of a research institute in kWh                                    |
| DE_KN_industrial3_dishwasher        | float        | Dishwasher energy consumption in a industrial building, part of a research institute in kWh                                       |
| DE_KN_industrial3_ev                | float        | Electric Vehicle charging energy in a industrial building, part of a research institute in kWh                                    |
| DE_KN_industrial3_grid_import       | float        | Energy imported from the public grid in a industrial building, part of a research institute in kWh                                |
| DE_KN_industrial3_machine_1         | float        | Energy consumption of an industrial- or research-machine in a industrial building, part of a research institute in kWh            |
| DE_KN_industrial3_machine_2         | float        | Energy consumption of an industrial- or research-machine in a industrial building, part of a research institute in kWh            |
| DE_KN_industrial3_machine_3         | float        | Energy consumption of an industrial- or research-machine in a industrial building, part of a research institute in kWh            |
| DE_KN_industrial3_machine_4         | float        | Energy consumption of an industrial- or research-machine in a industrial building, part of a research institute in kWh            |
| DE_KN_industrial3_machine_5         | float        | Energy consumption of an industrial- or research-machine in a industrial building, part of a research institute in kWh            |
| DE_KN_industrial3_pv_facade         | float        | Total Photovoltaic energy generation in a industrial building, part of a research institute in kWh                                |
| DE_KN_industrial3_pv_roof           | float        | Total Photovoltaic energy generation in a industrial building, part of a research institute in kWh                                |
| DE_KN_industrial3_refrigerator      | float        | Refrigerator energy consumption in a industrial building, part of a research institute in kWh                                     |
| DE_KN_industrial3_ventilation       | float        | Ventilation energy consumption in a industrial building, part of a research institute in kWh                                      |
| DE_KN_public1_grid_import           | float        | Energy imported from the public grid in a school building, located in the urban area in kWh                                       |
| DE_KN_public2_grid_import           | float        | Energy imported from the public grid in a school building, located in the urban area in kWh                                       |
| DE_KN_residential1_dishwasher       | float        | Dishwasher energy consumption in a residential building, located in the suburban area in kWh                                      |
| DE_KN_residential1_freezer          | float        | Freezer energy consumption in a residential building, located in the suburban area in kWh                                         |
| DE_KN_residential1_grid_import      | float        | Energy imported from the public grid in a residential building, located in the suburban area in kWh                               |
| DE_KN_residential1_heat_pump        | float        | Heat pump energy consumption in a residential building, located in the suburban area in kWh                                       |
| DE_KN_residential1_pv               | float        | Total Photovoltaic energy generation in a residential building, located in the suburban area in kWh                               |
| DE_KN_residential1_washing_machine  | float        | Washing machine energy consumption in a residential building, located in the suburban area in kWh                                 |
| DE_KN_residential2_circulation_pump | float        | Circulation pump energy consumption in a residential building, located in the suburban area in kWh                                |
| DE_KN_residential2_dishwasher       | float        | Dishwasher energy consumption in a residential building, located in the suburban area in kWh                                      |
| DE_KN_residential2_freezer          | float        | Freezer energy consumption in a residential building, located in the suburban area in kWh                                         |
| DE_KN_residential2_grid_import      | float        | Energy imported from the public grid in a residential building, located in the suburban area in kWh                               |
| DE_KN_residential2_washing_machine  | float        | Washing machine energy consumption in a residential building, located in the suburban area in kWh                                 |
| DE_KN_residential3_circulation_pump | float        | Circulation pump energy consumption in a residential building, located in the urban area in kWh                                   |
| DE_KN_residential3_dishwasher       | float        | Dishwasher energy consumption in a residential building, located in the urban area in kWh                                         |
| DE_KN_residential3_freezer          | float        | Freezer energy consumption in a residential building, located in the urban area in kWh                                            |
| DE_KN_residential3_grid_export      | float        | Energy exported to the public grid in a residential building, located in the urban area in kWh                                    |
| DE_KN_residential3_grid_import      | float        | Energy imported from the public grid in a residential building, located in the urban area in kWh                                  |
| DE_KN_residential3_pv               | float        | Total Photovoltaic energy generation in a residential building, located in the urban area in kWh                                  |
| DE_KN_residential3_refrigerator     | float        | Refrigerator energy consumption in a residential building, located in the urban area in kWh                                       |
| DE_KN_residential3_washing_machine  | float        | Washing machine energy consumption in a residential building, located in the urban area in kWh                                    |
| DE_KN_residential4_dishwasher       | float        | Dishwasher energy consumption in a residential building, located in the urban area in kWh                                         |
| DE_KN_residential4_ev               | float        | Electric Vehicle charging energy in a residential building, located in the urban area in kWh                                      |
| DE_KN_residential4_freezer          | float        | Freezer energy consumption in a residential building, located in the urban area in kWh                                            |
| DE_KN_residential4_grid_export      | float        | Energy exported to the public grid in a residential building, located in the urban area in kWh                                    |
| DE_KN_residential4_grid_import      | float        | Energy imported from the public grid in a residential building, located in the urban area in kWh                                  |
| DE_KN_residential4_heat_pump        | float        | Heat pump energy consumption in a residential building, located in the urban area in kWh                                          |
| DE_KN_residential4_pv               | float        | Total Photovoltaic energy generation in a residential building, located in the urban area in kWh                                  |
| DE_KN_residential4_refrigerator     | float        | Refrigerator energy consumption in a residential building, located in the urban area in kWh                                       |
| DE_KN_residential4_washing_machine  | float        | Washing machine energy consumption in a residential building, located in the urban area in kWh                                    |
| DE_KN_residential5_dishwasher       | float        | Dishwasher energy consumption in a residential apartment, located in the urban area in kWh                                        |
| DE_KN_residential5_grid_import      | float        | Energy imported from the public grid in a residential apartment, located in the urban area in kWh                                 |
| DE_KN_residential5_refrigerator     | float        | Refrigerator energy consumption in a residential apartment, located in the urban area in kWh                                      |
| DE_KN_residential5_washing_machine  | float        | Washing machine energy consumption in a residential apartment, located in the urban area in kWh                                   |
| DE_KN_residential6_circulation_pump | float        | Circulation pump energy consumption in a residential building, located in the urban area in kWh                                   |
| DE_KN_residential6_dishwasher       | float        | Dishwasher energy consumption in a residential building, located in the urban area in kWh                                         |
| DE_KN_residential6_freezer          | float        | Freezer energy consumption in a residential building, located in the urban area in kWh                                            |
| DE_KN_residential6_grid_export      | float        | Energy exported to the public grid in a residential building, located in the urban area in kWh                                    |
| DE_KN_residential6_grid_import      | float        | Energy imported from the public grid in a residential building, located in the urban area in kWh                                  |
| DE_KN_residential6_pv               | float        | Total Photovoltaic energy generation in a residential building, located in the urban area in kWh                                  |
| DE_KN_residential6_washing_machine  | float        | Washing machine energy consumption in a residential building, located in the urban area in kWh                                    |

#### Notes

High quality data: 2016-06-01 - 2016-06-10\
Phase out: 2017-01-04

Missing Columns\
AD: DE_KN_public1_grid_import (2014-12-11 - 2016-05-17, 2016-11-23 - 2019-05-02)\
AE: DE_KN_public2_grid_import (2014-12-11 - 2016-12-01, 2017-01-17 - 2019-05-02)\
AN: DE_KN_residential2_freezer (2014-12-11 - 2015-04-10, 2016-06-10 - 2019-05-02)\
BF: DE_KN_residential4_refrigerator (2014-12-11 - 2015-10-14, 2017-01-04 - 2019-05-02)\
AO: DE_KN_residential2_grid_import (2014-12-11 - 2015-04-15, 2017-02-01 - 2019-05-02)

## Feedback

Thank you for using data provided by Open Power System Data. If you have
any question or feedback, please do not hesitate to contact us.

For this data package, contact:
Adrian Minde <adrian.minde@isc-konstanz.de>

For general issues, find our team contact details on our website: [http://www.open-power-system-data.org](http://www.open-power-system-data.org)