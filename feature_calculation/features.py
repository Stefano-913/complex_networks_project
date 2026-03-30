from nx_feats import nx_funcs_list
from igraph_feats import ig_funcs_list

funcs_list = dict(**nx_funcs_list, **ig_funcs_list)

funcs_to_exe = {func : True for func in list(funcs_list)}

#check that functions listed in lists_in_common actually exist
assert(nx_funcs_list)

func_not_exe =[]
for func in func_not_exe:
    funcs_to_exe[func]= False


