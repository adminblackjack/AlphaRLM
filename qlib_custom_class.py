"""Qlib dataset handler for the AlphaRLM reward configurations."""

from qlib.contrib.data.handler import check_transform_proc
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.loader import QlibDataLoader


class CustomAlphaVrule(DataHandlerLP):
    """Load factor expressions in input order as alpha0, alpha1, ... and a return label."""

    def __init__(
        self,
        instruments="csi500",
        start_time=None,
        end_time=None,
        freq="day",
        infer_processors=(),
        learn_processors=None,
        fit_start_time=None,
        fit_end_time=None,
        process_type=DataHandlerLP.PTYPE_A,
        filter_pipe=None,
        inst_processors=None,
        *,
        fields,
        label=None,
        **kwargs,
    ):
        if learn_processors is None:
            learn_processors = [
                {"class": "DropnaLabel"},
                {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}},
            ]
        if label is None:
            label = (["Ref($close, -2)/Ref($close, -1) - 1"], ["LABEL0"])

        names = [f"alpha{i}" for i in range(len(fields))]
        loader = QlibDataLoader(
            config={"feature": (fields, names), "label": label},
            freq=freq,
            filter_pipe=filter_pipe,
            inst_processors=inst_processors,
        )
        super().__init__(
            instruments=instruments,
            start_time=start_time,
            end_time=end_time,
            data_loader=loader,
            infer_processors=check_transform_proc(infer_processors, fit_start_time, fit_end_time),
            learn_processors=check_transform_proc(learn_processors, fit_start_time, fit_end_time),
            process_type=process_type,
            **kwargs,
        )
