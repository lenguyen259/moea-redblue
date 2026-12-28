# Results of the first version

These files came with the first version of the paper (`paper/MOEA_RedBlue_IEEE_CEC.pdf`). The code that made them was never in this repository, so they cannot be reproduced and no result in the current paper depends on them. They are kept for the record.

They also show why the defense had to be measured with an exact attacker. `jf17k_defense_summary.csv` lists *negative* mean reductions for Hub-Lock and Random-Lock at every budget. Locking facts can never help an optimal attacker (theorem `blueteam_max_f1_antitone`), so the unlocked baseline attack in that table was not optimal.
