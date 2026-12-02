"""Choose NaKo sample cases for the viewer-export tests at test time, without naming participants.

The NaKo participant ids are not committed next to per-participant facts (such as "this case's
left torsion failed"), so the tests that need a case with a particular property find it in the
data instead of hard-coding it.
"""
import math
import os
from pathlib import Path

#: Environment variable that pins the failed-side case (a case id) instead of searching for one.
FAILED_SIDE_ENV = 'MORPH_NAKO_FAILED_SIDE_CASE'
#: File-name suffix of a NaKo sample segmentation (matches ``scripts/export_nako_viewer.FILE_SUFFIX``).
FILE_SUFFIX = '_30_PD_FS_SPC_COR.nii.gz'
#: Row-name suffix of a case in ``eval.xlsx``.
EVAL_ROW_SUFFIX = '_30_PD_FS_SPC_COR'
#: The ``eval.xlsx`` column of the head-line femoral antetorsion.
TORSION_COLUMN = 'AT_murphy_headline'


def first_case(seg_dir: Path):
    """The first NaKo sample case in sorted file order: "a normal case" for the export tests.

    :param seg_dir: Directory of the NaKo segmentations (``<id>_30_PD_FS_SPC_COR.nii.gz``).
    :return: The case id (the file name without the suffix), or ``None`` if there is no segmentation
        (or the directory does not exist).
    """
    files = sorted(Path(seg_dir).glob(f'*{FILE_SUFFIX}')) if Path(seg_dir).exists() else []
    return files[0].name[:-len(FILE_SUFFIX)] if files else None


def failed_side_case(seg_dir: Path, eval_path: Path):
    """Find a NaKo sample case whose head-line torsion failed on a patient side.

    Reads ``eval.xlsx`` (index ``(<id>_30_PD_FS_SPC_COR, patient side)``) and returns the first row,
    in table order, whose ``AT_murphy_headline`` is NaN and whose segmentation is present in
    ``seg_dir``. If ``MORPH_NAKO_FAILED_SIDE_CASE`` is set, only that case is considered (it must
    still have a NaN row, or ``None`` is returned so the test skips rather than tests a wrong case).

    :param seg_dir: Directory of the NaKo segmentations.
    :param eval_path: Path of ``eval.xlsx``.
    :return: ``(case_id, patient_side)`` with ``patient_side`` ``'patient_left'`` or
        ``'patient_right'``, or ``None`` if the table or the data is missing or no such case exists.
    """
    seg_dir, eval_path = Path(seg_dir), Path(eval_path)
    if not seg_dir.exists() or not eval_path.exists():
        return None
    import pandas as pd  # only needed when the data is present
    table = pd.read_excel(eval_path, index_col=[0, 1])
    pinned = os.environ.get(FAILED_SIDE_ENV)
    for (row, side), value in table[TORSION_COLUMN].items():
        if not (isinstance(value, float) and math.isnan(value)):
            continue
        case = str(row)[:-len(EVAL_ROW_SUFFIX)] if str(row).endswith(EVAL_ROW_SUFFIX) else str(row)
        if pinned and case != pinned:
            continue
        if (seg_dir / f'{case}{FILE_SUFFIX}').exists():
            return case, f'patient_{side}'
    return None
