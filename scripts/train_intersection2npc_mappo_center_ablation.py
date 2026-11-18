"""Fresh center training from a saved JOINT reference; no critic_only defaults."""
import sys
from train_intersection2npc_module_ablation import main

if __name__ == '__main__':
    sys.argv[1:1] = ['--variant', 'no_evaluation']
    main()
