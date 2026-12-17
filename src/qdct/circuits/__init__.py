"""Dense reference matrices, the elementary gates, and the circuits of the paper gate by gate.

Everything here is for small n or for checking; only the gates and the small DCT-IV blocks are used to
build the transforms.  Depends on qdct.tt.

    reference         dense matrices of the DCT and DST, types I to IV, and of the DFT
    gates             the elementary gates
    gate_network      the DCT-IV network as a list of gates
    contract_orders   its contraction gate by gate, in several orders
    flag_cell         one gate list for DCT-II and DCT-IV, selected by a flag bit
    dst_circuit       the DCT-IV and DST-IV cell gate by gate"""
