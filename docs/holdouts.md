# Which observations are still held out?

The H100 and RTX 4090 simulations, both historical timing studies and the final Blackwell simulation design have been opened. Use these profiles, draws and tables for replication or development. For a new confirmatory study, reserve a distinct target before tuning. Keep the exposure history when describing a new test on related hardware.

| Evidence | Reservation | Frozen methods | Opening record |
|---|---|---|---|
| H100 simulation and W7800 measurements | [Original reservation](https://github.com/nazeeh111/Kernel-Atlas/commit/8d467f05c3efeabe0e07a183905996f14fd2570a) | [Initial freeze](https://github.com/nazeeh111/Kernel-Atlas/commit/7652928396741ab2aac9ddb0c372a6d7716e9a80) | [Access](../traces/open.json) |
| RTX 4090 simulation | [Follow-up reservation](https://github.com/nazeeh111/Kernel-Atlas/commit/b7e3613b5157c5a5aa22be59120e84b439485c49) | [Follow-up freeze](https://github.com/nazeeh111/Kernel-Atlas/commit/39a19af6e52c089e117831e1450cb1e82cd1e93a) | [Access](../traces/ada/open.json) |
| RTX 2080 Ti archival prediction test | [Turing tables](https://github.com/nazeeh111/Kernel-Atlas/commit/6ce9fe69d94a9b45e9a7baea5b8ce8983a0f6aa7) | [Procedure](https://github.com/nazeeh111/Kernel-Atlas/commit/8e1de98a9bbad6e8acac071b5c60a4b443b65320) and [committed predictions](https://github.com/nazeeh111/Kernel-Atlas/commit/d3677d5a420553d4071f916ed2d014580308b05c) | [Calibration](../traces/replication/open.json) and [scoring](../traces/replication/scoring.json) |
| B200 and RTX PRO 6000 Blackwell Server Edition simulations | [Final pair of profiles](https://github.com/nazeeh111/Kernel-Atlas/commit/d88cd4cd8b79fd67233facb72edccfc402e240dd) | [Final freeze](https://github.com/nazeeh111/Kernel-Atlas/commit/6c97eef1194dbb173719012ee62deac2cfd39815) | [Access](../traces/challenge/open.json) |

A simulation uses published descriptors and a specified latency model. An archival study uses previously recorded measurements. Access to a public timing table is distinct from access to the device that produced it. The recorded chronology documents a procedure in a shared project with public inputs. No independent custodian controlled the data.

Physical Hopper measurements were reserved at the outset. No physical GPU allocation was used. A live study needs its own frozen protocol, measured dispatch and safety checks, synchronized timing, and allocation evidence. Disclose prior exposure to the simulated profiles and historical measurements. The existing GPU implementation remains in place unless all live gates pass.
