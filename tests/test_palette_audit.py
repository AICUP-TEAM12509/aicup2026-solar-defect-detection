import cv2,numpy as np
from scipy.stats import spearmanr
from aicup_solar import palette_audit as pa
from aicup_solar.palette_manifold import restore_curve


def test_copied_mst_fit_matches_wp11_coverage_and_projection():
    gray=np.tile(np.arange(16,256,dtype=np.uint8),(24,1))
    rgb=cv2.cvtColor(cv2.applyColorMap(gray,cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)
    _,legacy=restore_curve(rgb);field,meta,signature=pa.fit_curve(rgb)
    assert meta['coverage']==legacy['coverage']
    assert abs(meta['projection_rmse']-legacy['projection_rmse'])<1e-10
    assert meta['legacy_oriented']==legacy['oriented']
    assert signature.shape==(32,3) and field.shape==gray.shape


def test_gray_monotonic_and_jet_nonmonotonic_are_automatic_statistics():
    gray=np.tile(np.arange(16,256,dtype=np.uint8),(12,1))
    _,mono,_=pa.fit_curve(np.repeat(gray[...,None],3,2))
    _,jet,_=pa.fit_curve(cv2.cvtColor(cv2.applyColorMap(gray,cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB))
    assert abs(mono['curve_luma_rho'])>.99
    assert abs(jet['curve_luma_rho'])<.95


def test_rare_endpoint_direction_can_correct_brightness_inversion():
    gray=np.tile(np.linspace(20,60,240).astype(np.uint8),(20,1));gray[:2,:20]=245
    rgb=cv2.cvtColor(cv2.applyColorMap(gray,cv2.COLORMAP_COOL),cv2.COLOR_BGR2RGB)
    field,meta,_=pa.fit_curve(rgb);mask=rgb.max(2)>10
    rho=spearmanr(gray[mask],field[mask]).statistic
    sign,counts=pa.tail_direction(field,mask,.1)
    assert rho<-.9 and sign==-1 and counts['left']<counts['right']
    assert rho*sign>.9


def test_failure_is_luminance_fallback_and_never_orients_empty_frame():
    rgb=np.zeros((12,16,3),np.uint8);field,meta,_=pa.fit_curve(rgb)
    restored,used=pa.restored_rank(rgb,field,meta,1)
    assert not used and not restored.any() and not meta['available']
    rgb[:]=[25,50,100];field,meta,_=pa.fit_curve(rgb)
    restored,used=pa.restored_rank(rgb,field,meta,1)
    assert not used
    np.testing.assert_array_equal(restored,cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))


def test_reversing_arc_direction_reverses_ranking_not_foreground():
    rgb=np.repeat(np.tile(np.arange(16,256,dtype=np.uint8),(10,1))[...,None],3,2)
    field,meta,_=pa.fit_curve(rgb)
    hot,used=pa.restored_rank(rgb,field,meta,1);cold,_=pa.restored_rank(rgb,field,meta,-1)
    assert used and np.isfinite(hot).all()
    assert spearmanr(hot.ravel(),cold.ravel()).statistic<-.99
