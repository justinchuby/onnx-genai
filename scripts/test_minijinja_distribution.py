"""Actual maintained source + adversarial synthetic distribution policy controls.

No Cargo, model runtime or real wheel acceptance is claimed by these fixtures.
"""
import importlib.util
import os
import subprocess
from pathlib import Path
import tempfile
import unittest
import zipfile
import tomllib

ROOT=Path(__file__).resolve().parents[1]
NAMES=('onnx-genai-minijinja','onnx-genai-minijinja-contrib')
def verifier(name):
    path=ROOT/'crates'/name/'verify_distribution.py'
    spec=importlib.util.spec_from_file_location(name.replace('-','_')+'_distribution',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
class MaintainedTemplateDistribution(unittest.TestCase):
    def setUp(self):
        self.modules=[verifier(name) for name in NAMES]
        self.expected={name:module.verify_source(ROOT) for name,module in zip(NAMES,self.modules)}
        self.version=tomllib.loads((ROOT/'Cargo.toml').read_text())['workspace']['package']['version']
    def write_wheel(self,path,change=None):
        with zipfile.ZipFile(path,'w') as wheel:
            for package,files in self.expected.items():
                for member,data in files.items():
                    if change is not None:
                        data=change(package,member,data)
                        if data is None:continue
                    wheel.writestr(f'nxrt/_third_party/{package}-{self.version}/{member}',data)
    def test_real_source_ledger_and_both_overlapping_package_prefixes(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'fixture.whl';self.write_wheel(path)
            for module in self.modules:module.verify_artifact(ROOT,path)
    def test_missing_apache_license_and_changed_source_refuse(self):
        for target,member in [(NAMES[0],'LICENSE'),(NAMES[1],'src/pycompat.rs')]:
            with self.subTest(member=member),tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/'fixture.whl';self.write_wheel(path,lambda package,name,data:(None if name=='LICENSE' else data+b'\n// changed source\n') if (package,name)==(target,member) else data)
                with self.assertRaisesRegex(ValueError,'omits|changed'):self.modules[NAMES.index(target)].verify_artifact(ROOT,path)
    def test_actual_contrib_stager_retains_all_tests_and_wheel_refuses_any_missing(self):
        package = NAMES[1]
        source = ROOT / 'crates' / package
        module = self.modules[1]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            executable = folder / 'stage-contrib'
            subprocess.run(['rustc', '+1.98.0', '--edition=2021', str(source / 'build.rs'),
                            '-o', str(executable)], check=True, capture_output=True)
            output = folder / 'out'
            output.mkdir()
            subprocess.run([str(executable)], check=True, capture_output=True, env={
                **os.environ, 'CARGO_MANIFEST_DIR': str(source), 'OUT_DIR': str(output),
                'CARGO_PKG_NAME': package, 'CARGO_PKG_VERSION': self.version,
            })
            staged = output / f'{package}-{self.version}'
            expected = self.expected[package]
            self.assertEqual({str(p.relative_to(staged)) for p in staged.rglob('*') if p.is_file()},
                             set(expected))
            for member, data in expected.items():
                self.assertEqual((staged / member).read_bytes(), data, member)
            wheel = folder / 'staged.whl'
            def write_staged(missing=None):
                with zipfile.ZipFile(wheel, 'w') as archive:
                    for member in expected:
                        if member != missing:
                            archive.write(staged / member, f'nxrt/_third_party/{staged.name}/{member}')
            write_staged()
            module.verify_artifact(ROOT, wheel)
            tests = [member for member in expected if member.startswith('tests/')]
            self.assertEqual(len(tests), 5)
            for missing in tests:
                with self.subTest(missing=missing):
                    write_staged(missing)
                    with self.assertRaisesRegex(ValueError, 'omits template source: tests/'):
                        module.verify_artifact(ROOT, wheel)

    def test_packaged_contrib_cannot_fall_back_to_original_registry_core(self):
        module=self.modules[1];original=self.expected[NAMES[1]]['Cargo.toml']
        # Removing a local path is legitimate registry normalization. Changing
        # package identity/source under the same Rust alias is not.
        normalized=original.decode().replace('path = "../onnx-genai-minijinja"\n','')
        module.validate_manifest(original,normalized.encode(),self.version)
        for bad in [normalized.replace('package = "onnx-genai-minijinja"','package = "minijinja"'),normalized.replace('version = "='+self.version+'"','version = "3.1.0"')]:
            with self.assertRaisesRegex(ValueError,'dependency'):module.validate_manifest(original,bad.encode(),self.version)
    def test_real_cargo_list_regression_requires_all_preserved_test_members(self):
        # Exact stdout from cargo package --list before tests/** was included.
        # This is a real negative member list, not a successful package claim.
        module=self.modules[1]
        listing=(ROOT/'scripts/fixtures/minijinja-contrib-package-list-before-tests.txt').read_text()
        tests=sorted(name for name in self.expected[NAMES[1]] if name.startswith('tests/'))
        self.assertEqual(len(tests),5)
        with self.assertRaisesRegex(ValueError,'package list omits required source: tests/'):
            module.verify_package_list(ROOT,listing)
        # Membership-only positive control; actual corrected Cargo output is
        # independently supplied to the verifier's --package-list gate.
        module.verify_package_list(ROOT,listing+'\n'.join(tests)+'\n')
        for missing in tests:
            with self.subTest(missing=missing):
                reduced=listing+'\n'.join(name for name in tests if name!=missing)+'\n'
                with self.assertRaisesRegex(ValueError,'package list omits required source'):
                    module.verify_package_list(ROOT,reduced)
    def test_include_policy_cannot_hide_a_declared_test_target(self):
        for package,module in zip(NAMES,self.modules):
            expected=self.expected[package]
            bad=expected['Cargo.toml'].replace(b'"tests/**", ',b'')
            if any(name.startswith('tests/') for name in expected):
                with self.assertRaisesRegex(ValueError,'include omits required source: tests/'):
                    module.validate_package_selection(bad,expected)
    def test_packaged_feature_or_license_change_is_not_normalization(self):
        for package,module in zip(NAMES,self.modules):
            original=self.expected[package]['Cargo.toml'];data=original.decode()
            with self.subTest(package=package):
                with self.assertRaisesRegex(ValueError,'license'):module.validate_manifest(original,data.replace('license = "Apache-2.0"','license = "MIT"').encode(),self.version)
                field='pycompat = ["minijinja/builtins"]' if package.endswith('-contrib') else 'fuel = []'
                self.assertIn(field,data)
                with self.assertRaisesRegex(ValueError,'features'):module.validate_manifest(original,data.replace(field,field.replace('[]','["builtins"]') if '[]' in field else 'pycompat = []').encode(),self.version)
if __name__=='__main__':unittest.main()
