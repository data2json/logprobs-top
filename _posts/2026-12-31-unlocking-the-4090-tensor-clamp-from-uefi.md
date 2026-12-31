---
layout: post
title: "Unlocking the 4090 Tensor Clamp From the UEFI Pre-Driver Window"
subtitle: "Replaying NVIDIA's four-write Ada PLM unlock chain from a GRUB-chainloaded EFI app on a locked-down Ubuntu box, then sweeping 400→600 W to find where the headroom actually runs out."
date: 2026-12-31 02:00:00 +0000
tags: [uefi, nvidia, rtx-4090, ada, tensor, bare-metal, plm, power-sweep, gpu]
---

The RTX 4090 ships with a factory clamp on its tensor cores. Not a marketing SKU difference—an actual hardware gate, enforced by NVIDIA's **Privilege Level Mask (PLM)** on the PRI bus, that silently drops any attempt by the host or driver to rewrite the speed-override registers. The only entity allowed through the gate is signed firmware running in heavy-secure mode. There is no user-reachable hook *before the driver loads* on a running OS—except one: the **UEFI DXE pre-driver window**.

This is a field note on taking [`nv-uefi-unlocker`](https://github.com/physicsdolphin/nv-uefi-unlocker) `v2.3.0-rc7` (GPL-2.0-only, my own authorized research on my own hardware) and deploying it onto `thegreenbox`—a daily-driver Ubuntu desktop with an `efivarfs` that is **100% full** and a root partition with no room to compile—then measuring exactly how much tensor headroom the unlock buys once you stop fighting the power cap.

TL;DR: the clamp comes off cleanly (proven by register readback, the only proof that counts), the measured kernels blow straight past the **stock** theoretical ceilings, and the throughput-vs-power curve **rolls over hard at ~515 W**—so `600 W` is a waste and `550 W` is the real knee.

---

## The Gate, and the One Window That Beats It

`FEAT_OVR_PLM` (`0x00823804`) defaults to `0xffffff8f`: every privilege level can *read* the feature-override block, but only L3 (heavy-secure, inside authenticated firmware) can *write* it. So when you poke the speed-override selectors—

- **`SS0` / `FEAT_OVR_SM_SPD`** (`0x0082381c`): eight 4-bit fields, `bit3` = override-enable, `[2:0]` = rate (`0`=full, `1`=½, `2`=¼, `3`=⅛). Target: `0x88888888`.
- **`SS1` / `FEAT_OVR_SM_SPD_1`** (`0x00823820`): single field. Target: `0x8`.
- **`FEAT_READOUT_1`** (`0x00823818`): the *effective* value that comes back. All-zero = full speed.

—from the host, the writes are **silently discarded**. The driver can't do it. `nvidia-smi` can't do it. The only path is to let already-signed firmware do the write itself, in heavy-secure mode, by reusing its own gadgets. On Linux the classic vehicle is an initramfs kmod (the `gpu-unlock` lineage). The UEFI route does the same transaction one stage earlier, during DXE, then chainloads the real bootloader.

Two properties make this livable:

1. **`FEAT_OVR_PLM` lives in the always-on island.** An FLR (function-level reset) won't slam the gate shut again—which is why the compute unlock survives the reset that the GOP disconnect/reconnect dance triggers, while VRAM-geometry hacks don't.
2. **The unlock is volatile.** It's cleared by a full power-off or D3cold. So it isn't a flash—it's a transaction you **replay every single boot**. Nothing persistent is written to the card.

That last point is the whole safety story. Nothing is permanent; a cold boot is always a clean slate.

---

## Deploying Onto a Box That Fights Back

`thegreenbox` had two constraints that killed the happy path:

- **`efivarfs` is 100% full** (`857 B` free of `128 KiB`). Running `efibootmgr -c` to add an NVRAM boot entry would, at best, fail—at worst, brick the variable store. So: **zero NVRAM**. No new boot entries, ever.
- **Root is near-full and the git checkout has no prebuilt `BOOTX64.EFI`.** No room, no toolchain patience to compile a Rust `x86_64-unknown-uefi` loader in place.

The answer was a **GRUB chainload** with the prebuilt release zip:

1. Pull the exact `v2.3.0-rc7` release artifact, run `make-usbroot.sh --family ad102` to stage the payload set (all 8 `ad102` files SHA-verified, `markers: []`, **unarmed**).
2. Place `BOOTX64.EFI` in `/boot/efi/EFI/nv-uefi-unlocker/`, and the `.bin` payloads **flat at the ESP root**—because the loader reads `\booter_load_ad102.bin` from its own image volume root (confirmed by reading `tx.rs`, not by guessing).
3. Add a **non-default** GRUB `menuentry` that chainloads the EFI app by FAT UUID—with `GRUB_DEFAULT=0` still pointing at the normal Ubuntu entry and a visible `10 s` menu. The unlock is opt-in per boot, and the fallback is the untouched default.

Before touching anything I took a full ESP `EFI` tree backup (vfat is world-readable, so no `sudo` needed for the copy), saved `efibootmgr`/`grub.cfg`/`default-grub`/`40_custom`, the FAT UUID, and wrote a `RESTORE.md` with both the in-place rollback and an emergency live-USB restore. The unlocker's own constitution is strict about this: **never overwrite an ESP file**, no persistent boot entries, readback-or-it-didn't-happen. After install I confirmed Ubuntu's own `\EFI\BOOT\BOOTX64.EFI` was **byte-identical** to the backup (`6fe6e1bc…` match)—the installer added a sibling directory and a GRUB entry, and changed nothing else.

---

## Readback Is the Only Proof

Status codes lie. Return values lie. The *only* evidence the transaction fired is reading the registers back after the dust settles. Here's what `/boot/efi/loader.log` reported after the chain ran:

```
IDENTITY  10de:2684  chip 0x192000a1        (AD102, RTX 4090 — gate passed)
POST-BOOT FEAT_PLM = 0xffffffff             (gate forced open: L3-write now host-write)
          XVE_PLM / RECONFIG_PLM = 0xffffffff
SELECTOR  RESULT: SS0 = 0x88888888  SS1 = 0x8
READOUT_1 = 0x00000000                      (every SM speed field: FULL)
POST-FLR  selectors survived
POST-GOP  selectors survived
HANDOFF   ada: ss0_unlock=true ss1_unlock=true plm_open=true dstate=D0
          → chainload \EFI\ubuntu\shimx64.efi → Ubuntu
```

`FEAT_OVR_PLM` went `0xffffff8f → 0xffffffff`. `SS0`/`SS1` took the target values. `FEAT_READOUT_1` came back **all zero**—the effective speed is full across every SM field. And critically, the selectors **survived both the FLR and the GOP reconnect**, which is exactly the always-on-island behavior the mechanism promises. The box then handed off to shim and booted Ubuntu normally.

It's running. Now the fun part.

---

## Lining Up Against the Theoretical Ceilings

Dense `8192³` matmuls with FP32 accumulate (`allow_tf32=True`, reduced-precision reduction off), plus an FP8 `_scaled_mm` and a rectangular `4096×11008×4096` BF16 MLP. Here are the **stock vs. unlocked** 4090 theoretical dense-tensor ceilings (TFLOPS) and the first run at the stock `450 W` cap:

| Kernel | Measured @ `450 W` | Stock ceiling | Unlocked ceiling | % of **stock** | % of **unlocked** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TF32 | `141.8` | `82.6` | `165.2` | **`172%`** | `86%` |
| FP16 | `177.7` | `165.2` | `330.3` | **`108%`** | `54%` |
| BF16 | `147.2` | `165.2` | `330.3` | `89%` | `45%` |
| FP8 (`e`) | `367.7` | `330.3` | `660.6` | **`111%`** | `56%` |
| BF16 MLP | `193.7` | `165.2` | `330.3` | **`117%`** | `59%` |

The measured kernels **exceed the stock ceilings** on four of five workloads—TF32 at `172%` of stock is the loudest signal. You cannot do that with the clamp in place; the half/quarter-rate SM throttle would cap TF32 at `82.6`. This is independent confirmation, from the compute side, that the register readback was telling the truth.

(BF16 lagging FP16 here isn't a measurement error—it's a cuBLAS kernel-selection quirk on this Torch build that recurs through the whole sweep. More on that below.)

---

## The Power Sweep: Where the Headroom Actually Ends

So the clamp is off. The obvious next question: is throughput now limited by the **power cap** or by the **silicon**? I swept `400 → 600 W` (`nvidia-smi -pl`), sampling draw at `100 ms`, restoring the default on exit. FP16 TFLOPS and the dense-matmul peak draw:

| Cap | TF32 | BF16 | FP16 | FP8 | BF16 MLP | Peak draw (dense) | FP16 marginal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `400 W` | `126.8` | `141.9` | `170.2` | `354.7` | `189.8` | `371 W` | — |
| `450 W` | `142.4` | `147.5` | `177.9` | `365.9` | `195.5` | `412 W` | `+4.5%` |
| `500 W` | `149.4` | `152.8` | `185.5` | `381.1` | `202.4` | `456 W` | `+4.3%` |
| `550 W` | `155.6` | `157.1` | `190.9` | `390.8` | `205.7` | `504 W` | `+2.9%` |
| `600 W` | `157.5` | `157.2` | `192.5` | `395.3` | `206.5` | **`514 W`** | **`+0.8%`** |

The story is in the **peak-draw column**, not the TFLOPS. Up to `550 W` the dense matmuls track the cap almost perfectly (`92%` of budget spent). Then at a `600 W` cap the draw rises only **`~10 W`** (`504 → 514`) and flat-out refuses to spend the rest. The silicon hits a clock/voltage wall around **`~515 W`** on these kernels—the power limit stops being the binding constraint. That's why `550 → 600 W` buys essentially nothing:

- TF32 `+1.2%`, FP16 `+0.8%`, FP8 `+1.2%`, MLP `+0.4%`, **BF16 dead flat (`+0.1%`)**.
- FP16 perf/watt falls the whole way: `0.459 → 0.432 → 0.407 → 0.379 → 0.374` TFLOPS/W. Every step up costs more per TFLOP.

The FP8 and MLP kernels never even approach the cap—they're **clock/kernel-bound**, pulling only `~363–382 W` at the `550/600 W` caps. They'd run the same on a `500 W` cap.

> **A note on the two `450 W` rows.** The ceiling table above and the sweep table report slightly different numbers at `450 W` (`141.8` vs `142.4` TF32, etc.). That isn't a transcription slip—they're two separate runs: the ceiling figures are a standalone benchmark at the stock default cap, and the sweep row is the `450 W` point measured inside the `400→600 W` pass. The `~0.5%` spread is ordinary run-to-run variance (thermal state, clock-boost jitter). I've left both as measured rather than reconcile them to a single number.

### The ~40% gap that isn't power, and isn't the clamp

At the `600 W` max, here's where each kernel lands against the *unlocked* ceiling:

| Kernel | @ `600 W` | % of unlocked ceiling |
| :--- | :---: | :---: |
| TF32 | `157.5` | **`95%`** |
| BF16 | `157.2` | `48%` |
| FP16 | `192.5` | `58%` |
| FP8 | `395.3` | `60%` |
| BF16 MLP | `206.5` | `63%` |

TF32 is basically maxed. But FP16/BF16/FP8 plateau at `~48–63%` of theoretical. That remaining gap is **neither power** (proven—the card won't draw past `514 W`) **nor the clamp** (gone—readback says so). It's real dense-matmul kernel efficiency on Ada. The proof is shape-dependence: square BF16 stalls at `157` (`48%`), but the rectangular MLP BF16 reaches `206` (`63%`) on the *same hardware, same precision, same boot*. The `330`/`660` paper peaks are idealized; cuBLAS with FP32 accumulate on a 4090 lives here.

---

## Operating Points

For anyone replaying this on their own card:

- **Daily driver: `450 W`** (stock default). Best efficiency, coolest/quietest, already ~`92%` of peak throughput.
- **Throughput jobs: `550 W`.** The knee. Captures all the gain that's physically there—FP16 `190.9`, which is `99%` of the `600 W` figure.
- **Never `600 W`.** Zero benefit, worst perf/watt, and the card won't even draw the extra budget.

And the unlock itself? It's a `~10 s` opt-in GRUB entry that replays a volatile transaction, writes nothing persistent, leaves the default boot path untouched, and proves itself by register readback every time. Cold-boot to undo. The clamp was never a physical limit—it was a lock, and the key was sitting in the pre-driver window the whole time.

---

*Hardware: RTX 4090 (`AD102`, `10de:2684`), Ubuntu desktop. Software: `nv-uefi-unlocker v2.3.0-rc7`, GPL-2.0-only. All register values are verbatim from the loader's on-ESP log; all TFLOPS are measured (30 warmup / 200+ timed iterations, FP32 accumulate). My own hardware, my own research.*
