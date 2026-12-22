import importlib
import unittest

import pymupdf

from local_review.studio.intake import examples, get_document, job_path, validate_pdf


class RuntimeTests(unittest.TestCase):
    def test_runtime_imports(self):
        for name in ('latest_vision', 'latest_vision_catalog', 'latest_vision_targeted', 'latest_w8',
                     'latest_w8_profiles', 'latest_w10', 'latest_records', 'latest_overlap', 'latest_pipeline'):
            with self.subTest(module=name):
                importlib.import_module('local_review.studio.' + name)

    def test_bundled_reader(self):
        from local_review.studio.latest_vision import digest
        from local_review.studio.latest_vision_targeted import TRAINED, TRAINED_HASHES

        self.assertEqual({name: digest(TRAINED / name) for name in TRAINED_HASHES}, TRAINED_HASHES)

    def test_catalog_and_pdf_validation(self):
        catalog = examples()
        self.assertEqual(len(catalog), 5)
        for identifier, item in catalog.items():
            with self.subTest(identifier=identifier):
                self.assertTrue(get_document(identifier)['pdf'].is_file())
                self.assertTrue(get_document(item['baseline_id'])['pdf'].is_file())
        with pymupdf.open() as doc:
            doc.new_page()
            self.assertEqual(validate_pdf(doc.tobytes()), 1)
        with self.assertRaises(ValueError):
            validate_pdf(b'not a PDF')
        with self.assertRaises(ValueError):
            job_path('../input.pdf')

    def test_policy_resources(self):
        from ocr_pipeline.survey_policies import master_codes
        from ocr_pipeline.common import load_config
        from ocr_pipeline.w8_hard.engine import PACKAGE, _policy_inputs
        from local_review.studio.latest_overlap import overlap_policy
        from local_review.studio.survey_catalog import catalog
        import yaml

        codes, surveys, _ = master_codes()
        self.assertTrue(codes and surveys['DETRITUS'])
        self.assertTrue(catalog()['defaults'])
        self.assertTrue(callable(overlap_policy().compare))
        config = yaml.safe_load((PACKAGE / 'current_pipeline_config.yaml').read_text(encoding='utf-8'))
        self.assertTrue(config['evidence_routing'])
        self.assertEqual(config['export']['conf_review'], 0.85)
        maps, rules = _policy_inputs('FROND_LOSS')
        self.assertTrue(maps or rules)
        self.assertEqual(load_config()['postprocess']['defaults'], {'ENTERED_BY': 'genAI', 'CHECKED_BY': ''})


if __name__ == '__main__':
    unittest.main()
