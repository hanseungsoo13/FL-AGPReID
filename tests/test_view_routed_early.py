import unittest
from unittest.mock import patch
import torch
from tools.cargo_view_routed_early import routed_extract

class ViewRouteTest(unittest.TestCase):
    def test_preserves_image_order_and_routes_by_view(self):
        items=[('a',1,0,'Ground'),('b',2,1,'Aerial'),('c',3,2,'Ground')]
        class Backbone:
            def load_state_dict(self,state): self.name=state['name']
        class Model: backbone=Backbone()
        def fake_extract(model,cfg,subset,batch):
            return torch.tensor([[10. if model.backbone.name=='Aerial' else 20., float(x[1])] for x in subset])
        with patch('tools.cargo_view_routed_early.extract',side_effect=fake_extract):
            out=routed_extract(Model(),None,items,{'Aerial':{'name':'Aerial'},'Ground':{'name':'Ground'}},4)
        torch.testing.assert_allclose(out,torch.tensor([[20.,1.],[10.,2.],[20.,3.]]))

if __name__=='__main__':unittest.main()
