"""Regression tests for zero-based MNE component IDs in the Qt ICA reviewer."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np


class ICAReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the actual list widgets without a display or participant data.
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen"}):
            try:
                from PyQt5.QtWidgets import QApplication
            except ImportError:
                raise unittest.SkipTest("The Qt reviewer requires PyQt5")
            cls.app = QApplication.instance() or QApplication([])
        scripts = Path(__file__).resolve().parents[1]
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            from common import tmspath_utils_adj
        cls.ui = tmspath_utils_adj

    def setUp(self):
        epochs = Mock()
        epochs.get_data.return_value = np.ones((2, 4, 10))
        ica = Mock(n_components_=4, exclude=[0, 3])
        ica.copy.return_value = ica
        ica.get_sources.return_value = epochs
        # The FFT, plots and background thread are independent of list indexing.
        updates = patch.object(self.ui.ICA_Application, "request_update")
        updates.start()
        self.addCleanup(updates.stop)
        self.window = self.ui.ICA_Application(ica, epochs)
        self.addCleanup(self.window.close)

    def test_initial_selection_and_round_trip(self):
        w = self.window
        self.assertEqual(w.get_bads(), [0, 3])
        self.assertEqual([w.list2.item(i).text() for i in range(2)], ["ICA000", "ICA003"])
        self.assertEqual([w.list1.item(i).text() for i in range(2)], ["ICA001", "ICA002"])
        w.list2.setCurrentRow(0)
        w.move_item_to_list1()
        self.assertEqual(w.changing_component, 0)
        self.assertEqual(w.ica.exclude, [3])
        w.list1.setCurrentRow(0)
        w.move_item_to_list2()
        self.assertEqual(w.ica.exclude, [0, 3])
        w.list1.setCurrentRow(1)  # sorted row 1 represents MNE component 2
        w.move_item_to_list2()
        self.assertEqual(w.changing_component, 2)
        w.close()
        self.assertEqual(w.returnValue.exclude, [0, 2, 3])

    def test_component_zero_is_not_the_overview(self):
        w = self.window
        for index in (0, 3):
            w.page_number_input.setText(str(index))
            w.go_to_page()
            page = w.stacked_widget.currentIndex()
            self.assertEqual(w.labels[page].text(), f"ICA{index:03d}")
            self.assertEqual(w.page_number_input.text(), str(index))
        w.page_number_input.setText("4")
        w.go_to_page()
        self.assertEqual(w.page_number_input.text(), "3")
        w.go_home()
        self.assertEqual(w.stacked_widget.currentIndex(), 0)
        self.assertEqual(w.page_number_input.text(), "")
        self.assertTrue(w.button_right.isEnabled())
        w.go_right()
        self.assertEqual(w.page_number_input.text(), "0")


if __name__ == "__main__":
    unittest.main()
