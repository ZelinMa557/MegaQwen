
uint gtid = thread_position_in_grid.x;
uint tg_size = 512;
uint linear_tg = gtid / tg_size;
uint tid = gtid % tg_size;
uint sgid = tid / 32;
uint lid = tid % 32;
uint tiles_n = N[0] / 128;
uint tiles_m = M[0] / 128;
uint tgx = linear_tg % tiles_n;
uint tgy = linear_tg / tiles_n;
w8a8_gemm_impl<128, 128, 512, 32, 4, 4>(
    A, B, C, M[0], N[0], K[0], scale_a, scale_w, bias, nullptr, nullptr, false, 0,
    tiles_m, tiles_n, uint2(tgx, tgy), sgid, lid);
