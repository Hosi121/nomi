.section .rodata.trial_bank,"a"
.balign 16
.global trial_bank_start, trial_bank_end
trial_bank_start:
.incbin TRIAL_BANK
trial_bank_end:
