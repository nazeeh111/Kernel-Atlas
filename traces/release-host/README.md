# Host rebuild at 35d0fee

The transfer and graph records come from the [clean release checkout](https://github.com/nazeeh111/Kernel-Atlas/commit/35d0fee7ab8accfa19bf163fdeec8b7fd45fac63). The five JSON files are the original measurements, bills and graph interval analysis extracted from the local verification archive with SHA-256 `2500a92e65fb8503143aeccfb0cc099919677fc990b237d43389c45279a2dc29`.

The rebuilt PTX matches [the prior assembly](../clean-rebuild/transfer/transfer.ptx) byte for byte. Run `python3 -B scripts/host_series.py` to check both bills, the recorded program identities and the within-build resampling for all three checkouts. Each graph has one instrumented build and two timed builds. The shared CPU was under variable load. Keep the three time series separate. These measurements supply no physical GPU performance or allocation data.
