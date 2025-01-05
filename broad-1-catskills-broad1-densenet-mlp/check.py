import os
import typing
import crunch
import crunch.custom.utils
import crunch.utils
import numpy
import numpy.typing
import pandas
import scipy.stats


class ParticipantVisibleError(Exception):
    """Custom exception for errors related to participant visibility."""
    pass


tracer = crunch.utils.Tracer()


def check(
    prediction: pandas.DataFrame,
    data_directory_path: str,
    target_names: typing.List[str],
    phase_type = 'Testing'
):
    if "ALL" in target_names:
        target_names.remove("ALL")

    with tracer.log("Check for required columns"):
        difference = crunch.custom.utils.delta_message(
            {'cell_id', 'gene', 'prediction', 'sample'},
            set(prediction.columns),
        )

        if difference:
            raise ParticipantVisibleError(f"Columns do not match: {difference}")

    prediction.set_index("sample", drop=True, inplace=True)
    with tracer.log("Check for missing samples"):
        difference = crunch.custom.utils.delta_message(
            set(target_names),
            set(prediction.index.unique()),
        )

        if difference:
            raise ParticipantVisibleError(f"Samples do not match: {difference}")

    for target_name in tracer.loop(target_names, "Checking target -> {value}"):
        with tracer.log(f"Filter prediction at target"):
            prediction_slice = prediction[prediction.index == target_name]

        sdata = _read_zarr(data_directory_path, target_name)

        with tracer.log("Extract unique cell IDs where the group is either 'test' or 'validation'"):
            cell_ids = set(sdata['cell_id-group'].obs.query("group == 'test' or group == 'validation'")['cell_id'])
            gene_names = set(sdata['anucleus'].var.index)

        with tracer.log("Check for NaN values in predictions"):
            if prediction_slice.isnull().values.any():
                raise ParticipantVisibleError(f"Found NaN values for target `{target_name}`")

        with tracer.log("Check that all genes are present in predictions"):
            difference = crunch.custom.utils.delta_message(
                gene_names,
                set(prediction_slice['gene']),
            )

            if difference:
                raise ParticipantVisibleError(f"Gene names do not match for target `{target_name}`: {difference}")

        with tracer.log("Check that all cell IDs are present in predictions"):
            pcell_ids = set(prediction_slice['cell_id'])
            print("cell_ids", list(cell_ids)[0:5])
            print("pred_ids", list(pcell_ids)[0:5])
            difference = crunch.custom.utils.delta_message(
                cell_ids,
                pcell_ids)
            if difference:
                raise ParticipantVisibleError(f"Cell IDs do not match for target `{target_name}`: {difference}")

        with tracer.log("Check data types in the 'prediction' column"):
            if not pandas.api.types.is_numeric_dtype(prediction_slice['prediction']):
                raise ParticipantVisibleError(f"Found non-numeric values for target `{target_name}`")

        with tracer.log("Ensure all prediction values are positive"):
            if (prediction_slice['prediction'] < 0).any():
                raise ParticipantVisibleError(f"Found negative values for target `{target_name}`")

        with tracer.log("Verify the size of predictions matches expectations"):
            expected = len(cell_ids) * len(gene_names)
            got = len(prediction_slice)

            if expected != got:
                raise ParticipantVisibleError(f"Row count for target `{target_name}` should be {expected} ({len(cell_ids)} cell ids * {len(gene_names)} gene names), but got {got}")


def _read_zarr(
    data_directory_path: str,
    target_name: str
):
    zar_data = os.path.join(data_directory_path, f"{target_name}.zarr")

    with tracer.log("Importing spatialdata"):
        import spatialdata

    with tracer.log("Read the Zarr data"):
        sdata = spatialdata.read_zarr(zar_data, selection=("tables",))

    return sdata

if __name__=="__main__":
    target = 'UC1_I'
    prediction = pandas.read_csv(f'resources/{target}_predictions.csv')
    prediction['sample'] = target
    data_directory_path = 'data'
    target_names = [target]
    check(
        prediction,
        data_directory_path,
        target_names)

    
