# Copy the first K (default 8: 2019-01-01 to 01-02) six-hourly records of the ERA5 wind files with the same
# variables, attributes and compression; the timed runs integrate 100 steps of 15 s from 2019-01-01, so the
# head of the year suffices.  usage: python era5_head.py <src_dir> <dst_dir> [K]
import sys
from pathlib import Path
import netCDF4 as nc


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    src, dst = Path(args[0]), Path(args[1])
    dst.mkdir(parents=True, exist_ok=True)
    k_records = int(args[2]) if len(args) > 2 else 8
    for f in sorted(src.glob("*.nc")):
        with nc.Dataset(f) as a, nc.Dataset(dst / f.name, "w", format=a.data_model) as b:
            b.setncatts({k: a.getncattr(k) for k in a.ncattrs()})
            for k, dim in a.dimensions.items():
                b.createDimension(k, k_records if k == "valid_time" else len(dim))
            for k, v in a.variables.items():
                filt = v.filters() or {}
                fill = v.getncattr("_FillValue") if "_FillValue" in v.ncattrs() else None
                w = b.createVariable(k, v.datatype, v.dimensions, zlib=filt.get("zlib", False),
                                     shuffle=filt.get("shuffle", False), complevel=filt.get("complevel", 4) or 4,
                                     fill_value=fill)
                w.setncatts({x: v.getncattr(x) for x in v.ncattrs() if x != "_FillValue"})
                w[...] = v[:k_records] if v.dimensions and v.dimensions[0] == "valid_time" else v[...]
        print(f.name, "done")


if __name__ == "__main__":
    main()
