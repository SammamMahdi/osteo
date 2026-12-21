@echo off
REM Launch the weighted-fusion runs inside WSL, where the GPU environment lives.
REM Usage:  scripts\run_weighted_fusion.bat            (both modes, EfficientNetB0, 7 configs, then push)
REM         scripts\run_weighted_fusion.bat all        (every teacher combination, all three students)
REM         scripts\run_weighted_fusion.bat nopush     (leave the commit to you)
REM To narrow it, set the variable inside WSL instead, e.g.
REM         wsl bash -lc "cd /mnt/d/FA019/new && OSTEO_FUSION_CONFIGS=ENB5+D201 bash ./scripts/run_weighted_fusion.sh"
setlocal
wsl bash -lc "cd /mnt/d/FA019/new && bash ./scripts/run_weighted_fusion.sh %*"
endlocal
