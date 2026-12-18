# This module should allow the brightify user to:
# I. Check the statistics of his original input data, and if it's sufficient for the desired resolution of the brightify calculations.
# II. Find out the geometry of his data automatically, or specify it manually.
# III. Generate (resample) more "synthetic" data that is similar to the original input data, using kdsource, in order to increase the statistics.
# IV. Check how close the generated data is to other data (in particular to the original input data, i.e. if it converges)

# implemented methods:
# 1. read mcpl into dataframe, only the needed columns
# Or read many mcpls into a generator of dataframes.
# 2. write dataframe to mcpl
# 3. detect geometry/metrics of data
# 4. perform kdsource fit based on a geometry and other parameters
# 5. resample to mcpl based on original mcpl and fit output
# 6. comparing of two dataframes, using of different metrics: see data_comparison.py

# ----- IMPORTS -----
import sys
import os
from pathlib import Path
from numbers import Integral
import mcpl
import pandas as pd
import numpy as np
import kdsource.api as kds
import scipy.spatial.transform as st
from brightify.data_comparison import *
from xml.etree.ElementTree import parse
from collections.abc import Iterable, Iterator, Sequence
from typing import Union
import os
import sys
import tempfile
import traceback
from contextlib import closing


# ----- CONSTANTS -----

ALL_MCPL_COLS_ORDERED = ["ekin",
                   "pdgcode",
                   "x",
                   "y",
                   "z",
                   "ux",
                   "uy",
                   "uz",
                   "weight",
                   "time",
                   "polx",
                   "poly",
                   "polz",
                   "userflags"]

ALL_MCPL_COLS_SET = {
    "ekin", "pdgcode", "x", "y", "z", "ux", "uy", "uz",
    "weight", "time", "polx", "poly", "polz", "userflags",
}

ALL_MCPL_COLS_DEFAULT_VALUES = {
    "ekin": 0.0,
    "pdgcode": 2112, # neutron
    "x": 0.0,
    "y": 0.0,
    "z": 0.0,
    "ux": 0.0, # note that if all ux, uy and uz are zero, mcpl file cannot be written using kds
    "uy": 0.0,
    "uz": 0.0,
    "weight": 1.0,
    "time": 0.0,
    "polx": None, # for polx, poly, polz and userflags, the mcpl writing function allows None value
    "poly": None,
    "polz": None,
    "userflags": None,
}

ALL_MCPL_COLS_ALIASES = {
    "ekin": ["ekin", "e", "energy", "ekin_mev", "e_mev", "energy_mev", "mev"],
    "pdgcode": ["pdgcode", "pdg_code", "pdg", "pid", "p_id", "particle_id", "id", "particle", "kf"],
    "x": ["x", "pos_x", "posx", "x_pos", "xpos"],
    "y": ["y", "pos_y", "posy", "y_pos", "ypos"],
    "z": ["z", "pos_z", "posz", "z_pos", "zpos"],
    "ux": ["ux", "u_x", "x_u", "xu", "vx", "v_x", "x_v", "xv", "dir_x", "dirx", "x_dir", "xdir", "u", "velx", "vel_x", "xvel", "x_vel"],
    "uy": ["uy", "u_y", "y_u", "yu", "vy", "v_y", "y_v", "yv", "dir_y", "diry", "y_dir", "ydir", "v", "vely", "vel_y", "yvel", "y_vel"],
    "uz": ["uz", "u_z", "z_u", "zu", "vz", "v_z", "z_v", "zv", "dir_z", "dirz", "z_dir", "zdir", "w", "velz", "vel_z", "zvel", "z_vel"],
    "weight": ["weight", "w", "wt", "wgt", "weights", "weigt", "weigts"],
    "time": ["time", "t", "t_sec", "sec", "time_ns", "ns"],
    "polx": ["polx", "pol_x", "x_pol", "xpol"],
    "poly": ["poly", "pol_y", "y_pol", "ypol"],
    "polz": ["polz", "pol_z", "z_pol", "zpol"],
    "userflags": ["userflags", "user", "flags", "flag", "usr", "f"]
}

_PARTICLE_CODES = {"n": 2112, "e": 11, "p": 2212}

# ----- GENERAL -----

import io
import multiprocessing as mp
import os
import sys
import tempfile
import traceback
from typing import Any, Callable


def _child_runner(
    func: Callable[..., Any],
    kwargs_for_func: dict[str, Any],
    mute: bool,
    result_conn: Any,
    stderr_path: str,
) -> None:
    """Execute `func` in the child process while capturing stdout and stderr."""
    stdout_read_fd: int | None = None
    saved_stdout_fd: int | None = None
    saved_stderr_fd: int | None = None

    try:
        # Flush any buffered Python streams before redirecting file descriptors.
        sys.stdout.flush()
        sys.stderr.flush()

        # Redirect OS-level stderr (fd 2) to a file so C library crashes/messages
        # are preserved even if the process aborts or segfaults.
        saved_stderr_fd = os.dup(2)
        stderr_file = open(stderr_path, "wb")
        os.dup2(stderr_file.fileno(), 2)
        stderr_file.close()

        # Redirect OS-level stdout (fd 1) into a pipe so both Python print()
        # and C printf()/fd-1 writes can be streamed back to the parent.
        saved_stdout_fd = os.dup(1)
        stdout_read_fd, stdout_write_fd = os.pipe()
        os.dup2(stdout_write_fd, 1)
        os.close(stdout_write_fd)

        # Rebind sys.stdout / sys.stderr to line-buffered wrappers over fd 1 / fd 2.
        sys.stdout = io.TextIOWrapper(
            os.fdopen(1, "wb", closefd=False),
            line_buffering=True,
            write_through=True,
        )
        sys.stderr = io.TextIOWrapper(
            os.fdopen(2, "wb", closefd=False),
            line_buffering=True,
            write_through=True,
        )

        # Run the target function and stream captured stdout chunks to parent.
        # Note: For very large stdout volumes, consider streaming chunks over a
        # second pipe or file instead of buffering in memory.
        captured_chunks: list[bytes] = []
        try:
            return_value = func(**kwargs_for_func)
            payload: tuple[str, Any] = ("ok", return_value)
        except BaseException as exc:
            tb_text = traceback.format_exc()
            payload = ("exc", (exc, tb_text))

        sys.stdout.flush()
        sys.stderr.flush()

        # Restore original fd 1 before reading the pipe to EOF.
        os.dup2(saved_stdout_fd, 1)
        os.close(saved_stdout_fd)
        saved_stdout_fd = None

        while True:
            chunk = os.read(stdout_read_fd, 65536)
            if not chunk:
                break
            if not mute:
                captured_chunks.append(chunk)

        os.close(stdout_read_fd)
        stdout_read_fd = None

        result_conn.send(
            {
                "status": payload[0],
                "data": payload[1],
                "stdout": b"".join(captured_chunks) if not mute else b"",
            }
        )
    except BaseException as runner_exc:
        try:
            result_conn.send(
                {
                    "status": "runner_error",
                    "data": (runner_exc, traceback.format_exc()),
                    "stdout": b"",
                }
            )
        except Exception:
            pass
    finally:
        if stdout_read_fd is not None:
            try:
                os.close(stdout_read_fd)
            except OSError:
                pass
        if saved_stdout_fd is not None:
            try:
                os.dup2(saved_stdout_fd, 1)
                os.close(saved_stdout_fd)
            except OSError:
                pass
        if saved_stderr_fd is not None:
            try:
                os.dup2(saved_stderr_fd, 2)
                os.close(saved_stderr_fd)
            except OSError:
                pass
        try:
            result_conn.close()
        except Exception:
            pass


def run_isolated(
    func: Callable[..., Any],
    mute: bool = False,
    **kwargs_for_func: Any,
) -> Any:
    """
    Run `func(**kwargs_for_func)` in a new process.

    - Passes `func`'s return value back to the caller.
    - Forwards `func`'s stdout (including C-level stdout) to caller's stdout
      unless `mute=True`.
    - Raises a Python exception if `func` raises one or crashes the process.
    """
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)

    with tempfile.NamedTemporaryFile(delete=False) as tmp_stderr:
        stderr_path = tmp_stderr.name

    try:
        proc = ctx.Process(
            target=_child_runner,
            args=(func, kwargs_for_func, mute, child_conn, stderr_path),
        )
        proc.start()
        child_conn.close()

        message: dict[str, Any] | None = None
        try:
            if parent_conn.poll(timeout=None):
                message = parent_conn.recv()
        except EOFError:
            message = None
        finally:
            parent_conn.close()
            proc.join()

        with open(stderr_path, "rb") as f:
            stderr_bytes = f.read()

        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()

        if message is not None and not mute and message.get("stdout"):
            out_bytes = message["stdout"]
            buffer = getattr(sys.stdout, "buffer", None)
            if buffer is not None:
                buffer.write(out_bytes)
                buffer.flush()
            else:
                encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
                sys.stdout.write(out_bytes.decode(encoding, errors="replace"))
                sys.stdout.flush()

        # If the child crashed (e.g., segfault, abort, or non-zero exit without
        # sending a normal completion message), raise a clear Python error.
        if proc.exitcode is not None and proc.exitcode != 0:
            if proc.exitcode < 0:
                crash_desc = f"terminated by signal {-proc.exitcode}"
            else:
                crash_desc = f"exited with status {proc.exitcode}"

            details = f"Process {crash_desc} while running {func.__qualname__}."
            if stderr_text:
                details += f"\nCaptured stderr:\n{stderr_text}"
            raise RuntimeError(details)

        if message is None:
            details = f"Child process ended unexpectedly while running {func.__qualname__}."
            if stderr_text:
                details += f"\nCaptured stderr:\n{stderr_text}"
            raise RuntimeError(details)

        status = message["status"]
        if status == "ok":
            return message["data"]

        if status == "exc":
            exc, tb_text = message["data"]
            if stderr_text:
                raise RuntimeError(
                    f"{type(exc).__name__}: {exc}\n"
                    f"Captured stderr:\n{stderr_text}\n"
                    f"Child traceback:\n{tb_text}"
                ) from exc
            raise exc

        if status == "runner_error":
            runner_exc, tb_text = message["data"]
            raise RuntimeError(
                f"Wrapper runner error in {func.__qualname__}: {runner_exc}\n"
                f"Captured stderr:\n{stderr_text}\n"
                f"Traceback:\n{tb_text}"
            ) from runner_exc

        raise RuntimeError(f"Unknown child status {status!r} from {func.__qualname__}.")
    finally:
        try:
            os.remove(stderr_path)
        except OSError:
            pass



def remove_nans_of_df(
    data: pd.DataFrame, 
    exempt_columns: list = None, 
    ignore_index: bool = False,
    inplace: bool = False
) -> pd.DataFrame:
    """Remove rows containing missing values from selected columns.

    Parameters
    ----------
    data : pandas.DataFrame
        Source table.
    exempt_columns : iterable of object, optional
        Column names to exclude from the missing-value check. Comparisons are
        case-insensitive for string column names.
    ignore_index : bool, default False
        Reset the returned row index to 0-based integers.
    inplace : bool, default False
        Modify ``data`` and return it instead of copying.

    Returns
    -------
    pandas.DataFrame
        Filtered table.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")

    if exempt_columns is None:
        exempt_columns = []
    elif isinstance(exempt_columns, (str, bytes)):
        exempt_columns = [exempt_columns]

    df = data if inplace else data.copy()
    exempt_lower = {str(e).lower() for e in exempt_columns}
    cols_to_check = [
        col for col in df.columns
        if str(col).lower() not in exempt_lower
    ]

    if not cols_to_check:
        if inplace:
            if ignore_index:
                df.reset_index(drop=True, inplace=True)
            return df
        return df.reset_index(drop=True) if ignore_index else df

    if inplace:
        df.dropna(subset=cols_to_check, inplace=True)
        if ignore_index:
            df.reset_index(drop=True, inplace=True)
        return df
    else:
        return df.dropna(subset=cols_to_check, ignore_index=ignore_index)

def homogenize_df(
    data: pd.DataFrame, 
    explanation: dict = None, 
    exempt_columns: list = None,
    fill_defaults: bool = True,
    inplace=False,
) -> pd.DataFrame:
    """Normalize column names and fill standard MCPL fields.

    Explicit renaming from ``explanation`` is applied first. Remaining names
    are matched case-insensitively against ``ALL_MCPL_COLS_ALIASES``.
    Columns that are neither standard fields nor explicitly exempted are dropped.

    Parameters
    ----------
    data : pandas.DataFrame
        Source table.
    explanation : dict, optional
        Mapping from source column names to destination names.
    exempt_columns : iterable of object, optional
        Additional names to retain after normalization.
    fill_defaults : bool, default True
        Add missing standard MCPL columns using ``ALL_MCPL_COLS_DEFAULT_VALUES``.
    inplace : bool, default False
        Rename and filter ``data`` itself instead of operating on a copy.

    Returns
    -------
    pandas.DataFrame
        Table containing standard MCPL columns and retained exempt columns.

    Notes
    -----
    A target name introduced by ``explanation`` is retained only when it is a
    standard MCPL name or appears in ``exempt_columns``.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")
    if explanation is None:
        explanation = {}
    if not isinstance(explanation, dict):
        raise TypeError("explanation must be a dictionary.")
    if exempt_columns is None:
        exempt_columns = []
    elif isinstance(exempt_columns, (str, bytes)):
        exempt_columns = [exempt_columns]
    else:
        exempt_columns = list(exempt_columns)

    df = data if inplace else data.copy()

    rename_map = {}

    alias_to_standard = {}
    for std_col, aliases in ALL_MCPL_COLS_ALIASES.items():
        for alias in aliases:
            alias_to_standard[alias.lower()] = std_col

    exempt_lower = {str(e).lower() for e in exempt_columns}
    explanation_lower = {str(k).lower(): v for k, v in explanation.items()}

    for col in df.columns:
        col_str = str(col)
        col_lower = col_str.lower()

        if col_str in explanation:
            rename_map[col] = explanation[col_str]
        elif col_lower in explanation_lower:
            rename_map[col] = explanation_lower[col_lower]
        elif col_lower in alias_to_standard:
            rename_map[col] = alias_to_standard[col_lower]

    if rename_map:
        df.rename(columns=rename_map, inplace=True)

    # Normalize the spelling of standard names after explicit/automatic renaming.
    standard_name_map = {
        str(column).lower(): str(column)
        for column in ALL_MCPL_COLS_DEFAULT_VALUES
    }
    standard_columns_rename = {
        column: standard_name_map[str(column).lower()]
        for column in df.columns
        if str(column).lower() in standard_name_map
    }
    if standard_columns_rename:
        df.rename(columns=standard_columns_rename, inplace=True)

    duplicate_columns = df.columns[df.columns.duplicated()].tolist()
    if duplicate_columns:
        raise ValueError(
            f"Multiple source columns normalize to the same name: {duplicate_columns!r}"
        )

    valid_standard_cols = set(ALL_MCPL_COLS_DEFAULT_VALUES)
    cols_to_keep = [
        col for col in df.columns
        if col in valid_standard_cols or str(col).lower() in exempt_lower
    ]
    
    # Only re-index/filter if columns actually need dropping to avoid unnecessary copying
    if len(cols_to_keep) < len(df.columns):
        df = df[cols_to_keep]
    
    # Fill missing standard columns using scalar broadcasting (saves massive RAM)
    if fill_defaults:
        for std_col, default in ALL_MCPL_COLS_DEFAULT_VALUES.items():
            if std_col not in df.columns:
                df[std_col] = default  # Scalar assignment avoids np.full() memory allocation
                    
    return df

# ----- 1. -----

FilePathLike = Union[str, Path]
NInput = Union[int, Sequence[int], Iterable[int]]

def _normalize_columns(columns) -> list[str]:
    if columns is None:
        col_set = ALL_MCPL_COLS_SET
    elif isinstance(columns, str):
        col_set = {columns}
    else:
        col_set = set(columns)
    unknown = col_set.difference(ALL_MCPL_COLS_SET)
    if unknown:
        raise ValueError(f"Unknown MCPL columns: {sorted(unknown)!r}")
    return sorted(col_set, key=ALL_MCPL_COLS_ORDERED.index)


def _validate_filter_args(
    particle_type: str | None,
    range_filters: dict[str, tuple[float | None, float | None] | None] | None,
) -> set[str]:
    extra_cols: set[str] = set()
    if particle_type is not None:
        if particle_type not in _PARTICLE_CODES:
            raise ValueError("particle_type must be one of 'n', 'e', or 'p'.")
        extra_cols.add("pdgcode")
    if range_filters is not None:
        if not isinstance(range_filters, dict):
            raise TypeError("range_filters must be a dict or None.")
        for column, bounds in range_filters.items():
            if column not in ALL_MCPL_COLS_ORDERED:
                raise ValueError(f"Unknown filter column: {column!r}")
            if bounds is None:
                continue
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
                raise ValueError(f"Filter for {column!r} must be None or a (min, max) pair.")
            lower, upper = bounds
            if lower is not None and upper is not None and lower > upper:
                raise ValueError(
                    f"Filter minimum ({lower}) exceeds maximum ({upper}) for {column!r}."
                )
            extra_cols.add(column)
    return extra_cols


def _apply_chunk_filters(
    df: pd.DataFrame,
    particle_type: str | None = None,
    range_filters: dict[str, tuple[float | None, float | None] | None] | None = None,
) -> pd.DataFrame:
    if df.empty:
        return df
    if particle_type is not None:
        df = df.loc[df["pdgcode"] == _PARTICLE_CODES[particle_type]]
    if range_filters and not df.empty:
        for column, bounds in range_filters.items():
            if bounds is None or df.empty:
                continue
            lower, upper = bounds
            if lower is not None:
                df = df.loc[df[column] >= lower]
            if upper is not None:
                df = df.loc[df[column] <= upper]
    return df


def _block_to_df(p, ordered_cols: list[str]) -> pd.DataFrame:
    mapping = {
        "ekin": p.ekin,
        "pdgcode": p.pdgcode,
        "x": p.x,
        "y": p.y,
        "z": p.z,
        "ux": p.ux,
        "uy": p.uy,
        "uz": p.uz,
        "weight": p.weight,
        "time": p.time,
        "polx": p.polx,
        "poly": p.poly,
        "polz": p.polz,
        "userflags": p.userflags,
    }
    return pd.DataFrame({col: mapping[col] for col in ordered_cols})


def iter_df_chunks_from_mcpl(
    mcpl_file_path: FilePathLike,
    n: int = -1,
    chunk_size: int = 100_000,
    columns: Iterable[str] | str | None = None,
    particle_type: str | None = None,
    range_filters: dict[str, tuple[float | None, float | None] | None] | None = None,
) -> Iterator[pd.DataFrame]:
    """Yield filtered chunks projected back to requested ``columns``."""
    if isinstance(n, bool) or not isinstance(n, Integral) or n < -1:
        raise ValueError("n must be -1 or a non-negative integer.")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    n = int(n)
    chunk_size = int(chunk_size)
    output_cols = _normalize_columns(columns)
    extra_filter_cols = _validate_filter_args(particle_type, range_filters)
    read_cols = _normalize_columns(set(output_cols) | extra_filter_cols)

    if n == 0:
        return

    blocklength = chunk_size if n == -1 else max(1, min(n, chunk_size))

    emitted = 0
    with mcpl.MCPLFile(str(Path(mcpl_file_path).absolute()), blocklength=blocklength) as gen_file:
        for p in gen_file.particle_blocks:
            df = _block_to_df(p, read_cols)
            df = _apply_chunk_filters(df, particle_type=particle_type, range_filters=range_filters)
            if df.empty:
                continue
            df = df[output_cols]
            if n != -1:
                remaining = n - emitted
                if remaining <= 0:
                    break
                if len(df) > remaining:
                    df = df.iloc[:remaining]
            df = df.reset_index(drop=True)
            emitted += len(df)
            yield df
            if n != -1 and emitted >= n:
                break

def read_df_from_mcpl(
    mcpl_file_path,
    n: int = -1,
    columns: set = ALL_MCPL_COLS_SET,
    chunk_size: int = 100_000,
    particle_type: str | None = None,
    range_filters: dict[str, tuple[float | None, float | None] | None] | None = None,
) -> pd.DataFrame:
    """Read particles from an MCPL file into a single DataFrame."""
    ordered_cols = _normalize_columns(columns)
    if isinstance(n, bool) or not isinstance(n, Integral) or n < -1:
        raise ValueError("n must be -1 or a non-negative integer.")
    if int(n) == 0:
        return pd.DataFrame(columns=ordered_cols)

    with closing(
        iter_df_chunks_from_mcpl(
            mcpl_file_path,
            n=int(n),
            chunk_size=chunk_size,
            columns=ordered_cols,
            particle_type=particle_type,
            range_filters=range_filters,
        )
    ) as chunk_iter:
        datas = list(chunk_iter)
    if not datas:
        return pd.DataFrame(columns=ordered_cols)
    merged = pd.concat(datas, ignore_index=True)
    datas.clear()
    return merged


def iter_dfs_from_mcpl(
    mcpl_file_paths: Iterable[FilePathLike],
    n: NInput = -1,
    columns: set = ALL_MCPL_COLS_SET,
    chunk_size: int = 100_000,
    particle_type: str | None = None,
    range_filters: dict[str, tuple[float | None, float | None] | None] | None = None,
) -> Iterator[pd.DataFrame]:
    """Lazily yield a DataFrame for each MCPL file path in ``mcpl_file_paths``."""
    if isinstance(mcpl_file_paths, (str, bytes)) or not isinstance(mcpl_file_paths, Iterable):
        raise ValueError("mcpl_file_paths must be an iterable of file paths.")
    per_file_n_mode = (
        not isinstance(n, (Integral, bool))
        and not isinstance(n, (str, bytes))
        and isinstance(n, Iterable)
    )
    if not per_file_n_mode and (isinstance(n, bool) or not isinstance(n, Integral)):
        raise ValueError("n must be an int or an iterable of ints.")

    n_iter: Iterator[int] | None = None
    if per_file_n_mode:
        if isinstance(n, Sequence):
            n_list = list(n)
            for val in n_list:
                if isinstance(val, bool) or not isinstance(val, Integral) or val < -1:
                    raise ValueError(f"Each entry in n must be -1 or a non-negative int, got {val!r}.")
            n_iter = iter(n_list)
        else:
            def _validated_n_gen() -> Iterator[int]:
                for val in n:  # type: ignore[union-attr]
                    if isinstance(val, bool) or not isinstance(val, Integral) or val < -1:
                        raise ValueError(f"Each entry in n must be -1 or a non-negative int, got {val!r}.")
                    yield int(val)
            n_iter = _validated_n_gen()

    ordered_cols = _normalize_columns(columns)
    for file_path in mcpl_file_paths:
        if per_file_n_mode:
            assert n_iter is not None
            try:
                file_n = next(n_iter)
            except StopIteration as exc:
                raise ValueError("n iterable has fewer elements than mcpl_file_paths.") from exc
        else:
            file_n = int(n)  # type: ignore[arg-type]
        if file_n < -1:
            raise ValueError(f"n must be -1 or a non-negative integer, got {file_n}.")
        yield read_df_from_mcpl(
            file_path,
            n=file_n,
            columns=ordered_cols,
            chunk_size=chunk_size,
            particle_type=particle_type,
            range_filters=range_filters,
        )

    if per_file_n_mode:
        assert n_iter is not None
        try:
            next(n_iter)
            raise ValueError("n iterable has more elements than mcpl_file_paths.")
        except StopIteration:
            pass

# ----- 2. -----
def write_df_to_mcpl(
    data: pd.DataFrame,
    mcpl_file_path,
    double_prec: bool = False,
    force: bool = False,
    verbose = True,
    safe_dirs = True,
) -> None:
    """Write a DataFrame to an MCPL file using KDSource.

    Parameters
    ----------
    data : pandas.DataFrame
        Particle records. Supported fields are listed in
        ``ALL_MCPL_COLS_DEFAULT_VALUES``.
    mcpl_file_path : str or pathlib.Path
        Destination MCPL path.
    double_prec : bool, default False
        Request double precision for the MCPL output.
    force : bool, default False
        Overwrite an existing destination file.
    safe_dirs : bool, default True
        If True: if all directions (ux, uy, uz) in the input data are zero, or missing
        (and defaulting to zero unless the constant on module level is changed),
        then uz=1.0 is written. Or else the underlying writing method fails.
    Notes
    -----
    Missing standard fields are populated from ``ALL_MCPL_COLS_DEFAULT_VALUES``.
    Missing polarization and user-flag fields are passed as ``None``.
    KDSource/MCPL may reject invalid energies or unnormalized direction vectors.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")
    if not isinstance(double_prec, (bool, np.bool_)):
        raise TypeError("double_prec must be a bool.")
    if not isinstance(force, (bool, np.bool_)):
        raise TypeError("force must be a bool.")
    write_data = dict()
    N = len(data)
    for col, default in ALL_MCPL_COLS_DEFAULT_VALUES.items():
        if col in data.columns:
            write_data[col] = data[col]
        elif default is not None:
            write_data[col] = np.full(N, default)
        else:
            write_data[col] = None
    write_uz_1 = False
    if safe_dirs and N > 0:
        dirs_present = [col for col in ("ux", "uy", "uz") if col in data.columns]
        if not dirs_present:
            write_uz_1 = True
        else:
            write_uz_1 = bool(data[dirs_present].fillna(0).eq(0).to_numpy().all())
    if write_uz_1:
        write_data["uz"] = np.ones(N, dtype=np.float64)
    
    # call the write_mcpl method using the run_isolated wrapper to avoid kernel crash and see reasons for failure (e.g. bad columns, negative energy etc.)
    run_isolated(kds.write_mcpl, mute=(not verbose), filename=str(Path(mcpl_file_path).absolute()), **write_data, double_prec=double_prec, force=force)


# ----- 3. -----

def automatic_metrics(
    df: pd.DataFrame,
    trasl=None,
    rot=None,
    use_wavelength_for_neutrons: bool = True,
    prefer_cartesian_output: bool = True,
    allow_guide: bool = True,
):
    """Infer KDSource geometry metrics from an MCPL particle DataFrame.

    The coordinates and directions may first be translated and/or rotated.
    The input table is never modified. Constant or numerically zero weighted-
    variance fields are omitted.

    Parameters
    ----------
    df : pandas.DataFrame
        Particle records containing ``weight``, ``ekin``, ``x``, ``y``, ``z``,
        ``ux``, ``uy``, ``uz``, and ``time``.
    trasl : array-like of 3 floats, optional
        Cartesian translation subtracted from particle positions.
    rot : scipy.spatial.transform.Rotation or array-like, optional
        Rotation applied to positions and directions. A 4-vector is interpreted
        as a quaternion, a 3-vector as a rotation vector, and a 3x3 array as
        a rotation matrix.
    use_wavelength_for_neutrons : bool, default True
        Use ``Wavelength`` for low-energy neutron-like samples.
    prefer_cartesian_output : bool, default True
        Prefer ``SurfCircle`` instead of radial ``SurfR``/``SurfR2`` metrics
        for planar circular/annular data.
    allow_guide : bool, default True
        Allow selecting ``Guide`` for forward-propagating 3D beam-like data.

    Returns
    -------
    list
        Instantiated KDSource geometry metric objects.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    vars_list = ["ekin", "x", "y", "z", "ux", "uy", "uz", "time"]
    required = {"weight", *vars_list}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)!r}")

    weights = np.asarray(df["weight"].to_numpy(dtype=np.float64, copy=True))
    if weights.size != len(df) or np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("weight must contain finite, non-negative values.")
    w_sum = float(np.sum(weights))
    if not np.isfinite(w_sum) or w_sum <= 0:
        raise ValueError("weight must have a positive finite sum.")

    # ---------------------------------------------------------
    # 1. Apply User Transformation (trasl & rot) to Data First
    # ---------------------------------------------------------
    ekin_vals = df["ekin"].to_numpy(dtype=np.float64, copy=True)
    time_vals = df["time"].to_numpy(dtype=np.float64, copy=True)
    pos = df[["x", "y", "z"]].to_numpy(dtype=np.float64, copy=True)
    dir_vecs = df[["ux", "uy", "uz"]].to_numpy(dtype=np.float64, copy=True)

    numerical_values = np.column_stack((ekin_vals, pos, dir_vecs, time_vals))
    if np.any(~np.isfinite(numerical_values)):
        raise ValueError("Particle geometry columns must contain only finite values.")

    if rot is not None and not isinstance(rot, st.Rotation):
        rot_arr = np.asarray(rot, dtype=np.float64)
        if rot_arr.shape == (4,):
            rot = st.Rotation.from_quat(rot_arr)
        elif rot_arr.shape == (3, 3):
            rot = st.Rotation.from_matrix(rot_arr)
        elif rot_arr.shape == (3,):
            rot = st.Rotation.from_rotvec(rot_arr)
        else:
            raise ValueError("Invalid rot format supplied.")

    if trasl is not None:
        trasl_arr = np.asarray(trasl, dtype=np.float64)
        if trasl_arr.size != 3 or not np.all(np.isfinite(trasl_arr)):
            raise ValueError("trasl must contain exactly three finite values.")
        pos -= trasl_arr.reshape(1, 3)

    if rot is not None:
        pos = rot.apply(pos, inverse=True)
        dir_vecs = rot.apply(dir_vecs, inverse=True)

    transformed_data = np.column_stack((ekin_vals, pos, dir_vecs, time_vals))

    # ---------------------------------------------------------
    # 2. Compute Variable Weighted Variances in Aligned Frame
    # ---------------------------------------------------------
    is_variable = {}
    for i, var in enumerate(vars_list):
        col_data = transformed_data[:, i]
        w_mean = np.average(col_data, weights=weights)
        w_var = np.average((col_data - w_mean) ** 2, weights=weights)
        is_variable[var] = bool(np.isfinite(w_var) and w_var >= 1e-14)

    x_val = pos[:, 0]
    y_val = pos[:, 1]
    z_val = pos[:, 2]

    metrics = []

    # ---------------------------------------------------------
    # 3A. Energy Dimension (Energy, Wavelength, Lethargy)
    # ---------------------------------------------------------
    if is_variable["ekin"]:
        is_thermal_neutron = (
            use_wavelength_for_neutrons
            and float(np.median(ekin_vals)) < 1e-6
            and bool(np.all(ekin_vals > 0))
        )
        if is_thermal_neutron:
            metrics.append(kds.geom.Wavelength())
        elif np.all(ekin_vals > 0) and (float(np.max(ekin_vals)) / float(np.min(ekin_vals)) > 10.0):
            metrics.append(kds.geom.Lethargy(E0=float(np.max(ekin_vals))))
        else:
            metrics.append(kds.geom.Energy())

    # ---------------------------------------------------------
    # 3B. Position & Direction Dimensions
    #     (Guide, Vol, SurfXY, SurfCircle, SurfR, SurfR2,
    #      Isotrop, Polar, PolarMu)
    # ---------------------------------------------------------
    pos_active = is_variable["x"] or is_variable["y"] or is_variable["z"]
    xy_active = is_variable["x"] or is_variable["y"]
    z_is_constant = not is_variable["z"]
    dir_active = is_variable["ux"] or is_variable["uy"] or is_variable["uz"]

    # Normalize direction vectors safely for spherical/polar checks
    dir_norms = np.linalg.norm(dir_vecs, axis=1, keepdims=True)
    unit_dirs = np.divide(
        dir_vecs,
        dir_norms,
        out=np.zeros_like(dir_vecs),
        where=dir_norms > 0,
    )

    uz_vals = unit_dirs[:, 2]
    theta_vals = np.arccos(np.clip(uz_vals, -1.0, 1.0)) * (180.0 / np.pi)
    theta_w_mean = float(np.average(theta_vals, weights=weights))
    theta_w_std = float(np.sqrt(max(np.average((theta_vals - theta_w_mean) ** 2, weights=weights), 0.0)))

    # Mean resultant length R in [0, 1]: near 0 => isotropic, near 1 => collimated
    mean_dir_w = np.average(unit_dirs, axis=0, weights=weights)
    resultant_length = float(np.linalg.norm(mean_dir_w))

    guide_added = False
    if (
        allow_guide
        and xy_active
        and not z_is_constant
        and dir_active
        and float(np.average(uz_vals > 0.5, weights=weights)) > 0.8
        and theta_w_std < 30.0
    ):
        xwidth = float(np.max(np.abs(x_val)) * 2.0)
        yheight = float(np.max(np.abs(y_val)) * 2.0)
        zmax = float(np.max(z_val))
        if xwidth > 0.0 and yheight > 0.0:
            metrics.append(kds.geom.Guide(xwidth=xwidth, yheight=yheight, zmax=zmax))
            guide_added = True

    if not guide_added:
        if pos_active:
            if z_is_constant:
                z_fixed = float(np.average(z_val, weights=weights))
                xmin, xmax = float(np.min(x_val)), float(np.max(x_val))
                ymin, ymax = float(np.min(y_val)), float(np.max(y_val))

                r_vals = np.sqrt(x_val**2 + y_val**2)
                mean_r = float(np.average(r_vals, weights=weights))
                var_r = float(np.average((r_vals - mean_r) ** 2, weights=weights))
                rho_min = float(np.min(r_vals))
                rho_max = float(np.max(r_vals))

                # Detect circular/annular support vs. rectangular XY support
                is_polar = (
                    rho_max > 0.0
                    and np.sqrt(max(var_r, 0.0)) < max(mean_r * 0.5, 1e-12)
                    and (rho_min == 0.0 or rho_min > 0.1 * rho_max)
                )

                if is_polar:
                    if prefer_cartesian_output:
                        metrics.append(
                            kds.geom.SurfCircle(rho_min=rho_min, rho_max=rho_max, z=z_fixed)
                        )
                    else:
                        denom = max(rho_max**2 - rho_min**2, 1e-12)
                        expected_mean_r2 = rho_min**2 + 0.5 * denom
                        actual_mean_r2 = float(np.average(r_vals**2, weights=weights))
                        if expected_mean_r2 > 0.0 and abs(actual_mean_r2 - expected_mean_r2) / expected_mean_r2 < 0.2:
                            metrics.append(
                                kds.geom.SurfR2(rho_min=rho_min, rho_max=rho_max, z=z_fixed)
                            )
                        else:
                            metrics.append(
                                kds.geom.SurfR(rho_min=rho_min, rho_max=rho_max, z=z_fixed)
                            )
                else:
                    metrics.append(
                        kds.geom.SurfXY(
                            xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, z=z_fixed
                        )
                    )
            else:
                metrics.append(
                    kds.geom.Vol(
                        xmin=float(np.min(x_val)),
                        xmax=float(np.max(x_val)),
                        ymin=float(np.min(y_val)),
                        ymax=float(np.max(y_val)),
                        zmin=float(np.min(z_val)),
                        zmax=float(np.max(z_val)),
                    )
                )

        if dir_active:
            if resultant_length < 0.35 and theta_w_std > 35.0:
                metrics.append(
                    kds.geom.Isotrop(
                        keep_xdir=not is_variable["ux"],
                        keep_ydir=not is_variable["uy"],
                        keep_zdir=not is_variable["uz"],
                    )
                )
            elif theta_w_std < 15.0:
                metrics.append(kds.geom.Polar())
            else:
                metrics.append(kds.geom.PolarMu())

    # ---------------------------------------------------------
    # 3C. Time Dimension (Time, Decade)
    # ---------------------------------------------------------
    if is_variable["time"]:
        if np.all(time_vals > 0) and (float(np.max(time_vals)) / float(np.min(time_vals)) > 10.0):
            metrics.append(kds.geom.Decade())
        else:
            metrics.append(kds.geom.Time())

    return metrics

# ----- 4. -----

def load_source(xml_file_path, verbose=True):
    """Load the fitted KDSource model fields from an XML file.

    Parameters
    ----------
    xml_file_path : str or pathlib.Path
        KDSource model XML file.

    Returns
    -------
    dict
        Keys are ``J``, ``kernel``, ``PList``, ``Geom``, ``scaling``, and
        ``BW``. No fitting or resampling is performed.

    Raises
    ------
    ValueError
        If required XML fields are missing or have invalid values.
    """
    tree = parse(xml_file_path)
    root = tree.getroot()
    j_element = root.find("J")
    plist_element = root.find("PList")
    geom_element = root.find("Geom")
    scaling_element = root.find("scaling")
    bw_element = root.find("BW")
    missing = [
        name for name, element in (
            ("J", j_element),
            ("PList", plist_element),
            ("Geom", geom_element),
            ("scaling", scaling_element),
            ("BW", bw_element),
        )
        if element is None or element.text is None
    ]
    if missing:
        raise ValueError(f"Missing required XML fields: {missing!r}")

    J = np.double(j_element.text)
    kernel_el = root.find("kernel")
    if kernel_el is not None:
        kernel = kernel_el.text
    else:
        kernel = "g"
    if kernel == "g":
        kernel = "gaussian"
    elif kernel == "e":
        kernel = "epa"
    elif kernel == "b":
        kernel = "box"
    
    plist = kds.PList.load(plist_element)   
    geom = kds.Geometry.load(geom_element)
    scaling = np.asarray(scaling_element.text.split(), dtype=np.float64)
    variable_attribute = bw_element.attrib.get("variable")
    if variable_attribute is None:
        raise ValueError("Missing required XML attribute 'variable' on BW.")
    if bool(int(variable_attribute)):
        bw = np.fromfile(bw_element.text, dtype=np.float32).astype(np.float64)
    else:
        bw = np.double(bw_element.text)
    return {
        "J": J,
        "kernel": kernel,
        "PList": plist,
        "Geom": geom,
        "scaling": scaling,
        "BW": bw,
    }


def fit(mcpl_file_path, xml_file_path,
        bw_file_path = None,
        overwrite = False,
        copy_from_xml_path = None,
        copy_fields = None,
        pt="n",
        trasl = None,
        rot = None,
        switch_x2z = False,
        geometry: kds.Geometry | None = None,
        bw = "auto",
        J = 1,
        kernel = "gaussian",
        N = -1,
        skip = 0,
        scaling = None,
        importance = None,
        bw_kwargs = None,
        adjust_N = True,
        verbose=True):
    """Create, fit, and save a KDSource KDE model.

    Parameters
    ----------
    mcpl_file_path : str or pathlib.Path
        Input MCPL or MCPL.GZ file.
    xml_file_path : str or pathlib.Path
        Destination KDSource XML model.
    bw_file_path : str or pathlib.Path, optional
        Destination variable-bandwidth file. Defaults to ``xml_file_path`` with
        a ``.bws`` suffix.
    copy_from_xml_path : str or pathlib.Path, optional
        Existing model whose selected fields should be reused.
    copy_fields : iterable of str, optional
        Fields reused from ``copy_from_xml_path``: ``J``, ``kernel``, ``PList``,
        ``Geom``, ``scaling``, or ``BW``. ``None`` reuses all fields.
    pt : str, default "n"
        Particle type shorthand used to construct the KDSource PList.
    trasl : array-like, optional
        PList translation. A copied PList takes precedence.
    rot : array-like or scipy.spatial.transform.Rotation, optional
        PList rotation. A copied PList takes precedence.
    switch_x2z : bool, default False
        PList coordinate-axis switch. A copied PList takes precedence.
    geometry : kdsource.geom.Geometry, optional
        User geometry. If omitted, geometry is inferred from a 100,000-particle
        sample. A copied geometry takes precedence.
    bw : {"auto", "silv", "knn", "mlcv"} or float or array-like, default "auto"
        Bandwidth method or value. A copied BW field takes precedence.
    J : float, default 1
        Source intensity. A copied J field takes precedence.
    kernel : {"gaussian", "epa", "box"}, default "gaussian"
        Kernel name. A copied kernel field takes precedence.
    N : int, default -1
        Maximum number of particles used to fit. ``-1`` uses all particles.
    skip : int, default 0
        Number of initial fitting particles to skip.
    scaling : array-like, optional
        Scaling values for the geometry's variables. A copied scaling field takes precedence.
    importance : array-like, optional
        Importance values for the variables.
    bw_kwargs : dict, optional
        Keyword arguments for bandwidth optimization. Unsupported keys are
        discarded; absent ``grid`` values trigger several fitting attempts.
    adjust_N : bool, default True
        Adjust the saved source intensity for the fitted particle count.
    verbose : verbosity (True or False). False tries to mute the kdsource calls too using stdout redirect.
        
    Returns
    -------
    tuple[str, str | None]
        Absolute XML path and, if it exists, absolute bandwidth-file path.

    Raises
    ------
    RuntimeError
        If every bandwidth/grid fitting attempt fails.
    """
    if bw_kwargs is None:
        bw_kwargs = {}
    elif not isinstance(bw_kwargs, dict):
        raise TypeError("bw_kwargs must be a dictionary.")
    standard_variable_names = ["ekin", "x", "y", "z", "ux", "uy", "uz", "time"]
    if isinstance(N, bool) or not isinstance(N, Integral) or N < -1:
        raise ValueError("N must be -1 or a non-negative integer.")
    N = int(N)
    if isinstance(skip, bool) or not isinstance(skip, Integral) or skip < 0:
        raise ValueError("skip must be a non-negative integer.")
    skip = int(skip)
    for name, value in (("scaling", scaling), ("importance", importance)):
        if value is not None:
            value_array = np.asarray(value)
            if value_array.ndim != 1:
                raise ValueError(f"{name} must be a one-dimensional array.")

    # check file path parameters:
    mcpl_file_path = str(Path(mcpl_file_path).absolute())

    xml_file_path = Path(xml_file_path).absolute()
    if xml_file_path.exists():
        if overwrite:
            print("xml file already exists and will potentially be overwritten")
        else:
            raise ValueError("xml file already exists and overwrite = False")
    xml_file_path = str(xml_file_path)
    
    if bw_file_path is not None:
        bw_file_path = Path(bw_file_path).absolute()
        if bw_file_path.exists():
            if overwrite:
                print("bw file already exists and will potentially be overwritten")
            else:
                raise ValueError("bw file already exists and overwrite = False")
        bw_file_path = str(bw_file_path)
    else:
        bw_file_path = str(Path(xml_file_path).with_suffix(".bws").absolute())

    # check copy_from_xml_path and copy_fields:
    copy_from_xml_path = str(Path(copy_from_xml_path).absolute()) if copy_from_xml_path is not None else None
    copy_dict = {}
    if copy_from_xml_path is not None:
        if copy_fields is not None:
            if isinstance(copy_fields, str):
                copy_fields = [copy_fields]
            elif not isinstance(copy_fields, Iterable):
                raise TypeError("copy_fields must be an iterable of field names.")
            copy_fields = set(copy_fields)
            allowed_copy_fields = {"J", "kernel", "PList", "Geom", "scaling", "BW"}
            unknown_copy_fields = copy_fields.difference(allowed_copy_fields)
            if unknown_copy_fields:
                raise ValueError(f"Unknown copy_fields: {sorted(unknown_copy_fields)!r}")
        copy_dict = load_source(copy_from_xml_path, verbose=verbose)
        copy_dict = {k: v for k, v in copy_dict.items() if copy_fields is None or k in copy_fields}
        if verbose: print("Re-using values for fields "+str(list(copy_dict.keys()))+" from "+str(copy_from_xml_path))

    # --- make plist, geometry, source and then fit and save model xml ---
    # --------------------------------------------------------------------

    if "PList" in copy_dict:
        plist = copy_dict["PList"]
    else:
        plist = kds.PList(filename=str(Path(mcpl_file_path).absolute()),
                             pt=pt,
                             trasl=trasl, rot=rot, # Note here we enter trasl and rot.
                             switch_x2z=switch_x2z)
    # Update trasl and rot.
    trasl = plist.trasl
    rot = plist.rot
    
    if "Geom" in copy_dict:
        geometry = copy_dict["Geom"]
    if geometry is None:
        plist_N = plist.N
        parts, ws = plist.get(N=min(plist_N,100000)) # this already has trasl and rot applied.
        test_df = pd.DataFrame(parts, columns = standard_variable_names) # this still has trasl and rot applied.
        test_df["weight"] = ws
        auto_metrics = automatic_metrics(df=test_df, trasl=None, rot=None) # trasl and rot are already applied to test_df, so we don't need to apply them again here.
        if verbose: print("automatically found metrics:", str(auto_metrics))
        geometry = kds.Geometry(metrics=auto_metrics, trasl=trasl, rot=rot) # here, enter trasl and rot into the geometry.
        if verbose:
            print("automatically generated geometry's properties:")
            print("varnames:", geometry.varnames)
            print("units:", geometry.units)
            print("volunits:", geometry.volunits)
            print("dim:", geometry.dim)
    else:
        # User provided geometry
        pass

    # Ensure trasl and rot are the same.
    geometry.trasl = trasl # hopefully plist and geom use the exact same type/format for trasl and rot ...
    geometry.rot = rot # ...

    # Copy scaling if provided and reset importance:
    if "scaling" in copy_dict:
        scaling = copy_dict["scaling"]
        importance = None
        if verbose: print("importance was set to None because scaling from previous fit xml file is used.")

    # Check that scaling and/or importance are correct length
    geom_dim = geometry.dim
    if (scaling is not None and len(scaling) != geom_dim) or (importance is not None and len(importance) != geom_dim):
        raise ValueError("Scaling and/or importance have to be None or 1D arrays of length "+str(geom_dim))

    # Get more from the copy xml file:
    if "BW" in copy_dict:
        bw = copy_dict["BW"] # this value is never a str.
    if "J" in copy_dict:
        J = copy_dict["J"]
    if "kernel" in copy_dict:
        kernel = copy_dict["kernel"]

    # make the model:
    source = kds.KDSource(plist=plist, geom=geometry, bw=bw, J=J, kernel=kernel) # Unless bw is a str, source.bw_method = None.
    # this constructs a TreeKDE at source.kde, using kernel and bw as inputs.
    # If bw is a str, TreeKDE is set up using bw value 1.0.

    fitting_parameters = {"N":N, "skip":skip,
     "scaling":scaling, "importance":importance,
     "bw_method":None} # using bw_method = None, so the bw optimization is skipped if source.bw_method is None too.

    bw_method_name = bw if isinstance(bw, str) else None
    grid_allowed = True if bw_method_name in {"auto", "mlcv"} else False
    if not len(bw_kwargs) == 0: 
        # filter bw_kwargs so nothing crashes.
        allowed_bw_kwargs_all = {"weightfun", "maskfun"} # optimize_bw()
        allowed_bw_kwargs_auto = {"grid", "Nmlcv", "Nbatch", "Nknn", "show", "n_splits"} # bw_auto()
        allowed_bw_kwargs_silv = set()
        allowed_bw_kwargs_knn = {"K_eff", "k", "batch_size"} # bw_knn()
        allowed_bw_kwargs_mlcv = {"n_splits", "seed", "grid", "show"} # bw_mlcv()
        bw_kwargs = {k:v for k,v in bw_kwargs.items()
                    if k in allowed_bw_kwargs_all
                    or (bw_method_name == "auto" and k in allowed_bw_kwargs_auto)
                    or (bw_method_name == "silv" and k in allowed_bw_kwargs_silv)
                    or (bw_method_name == "knn" and k in allowed_bw_kwargs_knn)
                    or (bw_method_name == "mlcv" and k in allowed_bw_kwargs_mlcv)}
        if verbose: print("bw_kwargs that were accepted are:", str(bw_kwargs))

    no_grid = object()
    grids = [no_grid]
    if grid_allowed:
        if bw_kwargs.get("grid") is not None:
            grids = [bw_kwargs["grid"]] # length 1
        else:
            grids = [np.logspace(-0.1*(10*(i**0.5)+1), 0.1*(10*(i**0.5)**0.5+1), 10) for i in range(5)]

    fit_succeeded = False
    fit_errors = []
    for i_attempt, g in enumerate(grids):
        if fit_succeeded: break
        if g is not no_grid:
            bw_kwargs["grid"] = g
            if verbose: print("Using grid "+str(g))
        else:
            if verbose: print("Using no grid")
        try:
            # the fit call below sets the source.scaling variable (which the constructor doesnt do)
            source.fit(**fitting_parameters, **bw_kwargs) # does not require kernel
        except Exception as exc:
            fit_errors.append(f"attempt {i_attempt}: {exc}")
            if verbose: print("FAIL attempt index", str(i_attempt), "with parameters", str(fitting_parameters), "and", str(bw_kwargs), "error:", str(exc))
        else:
            fit_succeeded = True
            if verbose: print("SUCCESS attempt index", str(i_attempt), "with parameters", str(fitting_parameters), "and", str(bw_kwargs))

    if not fit_succeeded:
        message = "All fit attempts failed: " + "; ".join(fit_errors)
        raise RuntimeError(message)

    source.save(xmlfilename=xml_file_path, bwfile=bw_file_path, adjust_N=adjust_N)

    if Path(bw_file_path).exists():
        return xml_file_path, bw_file_path
    else:
        return xml_file_path, None


# ----- 5. -----
def resample(xml_file_path, mcpl_file_path, amount,
             rng=None,
             overwrite_if_exists=False,
             verbose=True):
    """Generate particles from a fitted KDSource model.

    Parameters
    ----------
    xml_file_path : str or pathlib.Path
        Fitted source model XML file.
    mcpl_file_path : str or pathlib.Path
        Destination MCPL file.
    amount : int
        Number of particles to generate.
    rng : object, optional
        Random-number generator accepted by KDSource.
    overwrite_if_exists : bool, default False
        Permit replacement of an existing destination file.

    Returns
    -------
    object
        Value returned by ``kds.resample_to_mcpl``, normally ``None``.
    """
    if isinstance(amount, bool) or not isinstance(amount, Integral) or amount < 0:
        raise ValueError("amount must be a non-negative integer.")
    if not isinstance(overwrite_if_exists, (bool, np.bool_)):
        raise TypeError("overwrite_if_exists must be a bool.")
    params = {"kds_sourcefile": str(Path(xml_file_path).absolute()),
              "destination_mcpl": str(Path(mcpl_file_path).absolute()),
              "nout": amount,
              "rng": rng,
              "force": overwrite_if_exists}
    if verbose: print("Resampling with parameters "+str(params))
    return run_isolated(kds.resample_to_mcpl, mute=(not verbose), **params)


# ----- 6. -----
# see data_comparison.py


# -------------- UNUSED / Not yet implemented: --------------

# def check_statistics(self, resolution):
#     """
#     Analyze the data and return a value between 0 and 1 that indicates how good the statistics is for the desired resolution.
#     """
#     return
