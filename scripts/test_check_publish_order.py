#!/usr/bin/env python3

import unittest
from pathlib import Path

import check_publish_order


def package(
    name: str,
    manifest_path: str,
    *,
    publish=None,
    dependencies: list[tuple[str, str | None]] | None = None,
) -> dict:
    return {
        "id": f"path+file://{manifest_path}#{name}@0.1.0",
        "name": name,
        "manifest_path": manifest_path,
        "publish": publish,
        "dependencies": [
            {
                "name": dependency,
                "path": f"/repo/{dependency}",
                "kind": kind,
            }
            for dependency, kind in dependencies or []
        ],
    }


def metadata(packages: list[dict]):
    return {
        "packages": packages,
        "workspace_members": [entry["id"] for entry in packages],
        "workspace_root": "/repo",
    }


class PublishOrderTests(unittest.TestCase):
    def test_dependent_ep_requires_published_ep_api_before_it(self):
        abi = "onnx-runtime-ep-api"
        provider = "onnx-runtime-ep-cpu"
        self.assertNotIn(abi, check_publish_order.EXCLUDED_PUBLISHABLE_PACKAGES)
        graph = metadata([
            package(abi, f"/repo/{abi}/Cargo.toml"),
            package(provider, f"/repo/{provider}/Cargo.toml", dependencies=[(abi, None)]),
        ])
        self.assertEqual(check_publish_order.validate_publish_order(
            [abi, provider], graph, frozenset()
        ), ([], 1))
        for order in ([provider], [provider, abi]):
            errors, _ = check_publish_order.validate_publish_order(order, graph, frozenset())
            self.assertTrue(errors, order)

    def test_path_only_dev_dependency_is_omitted_but_explicit_wildcard_is_not(self):
        dependency = {"name": "helper", "kind": "dev", "req": "*"}
        for declaration, expected in [
            ({"path": "../helper"}, False),
            ({"path": "../helper", "version": "*"}, True),
            ("*", True),
        ]:
            with self.subTest(declaration=declaration):
                self.assertEqual(check_publish_order.versioned_dev_dependency(
                    dependency, {"dev-dependencies": {"helper": declaration}}, {}
                ), expected)

    def test_inherited_renamed_target_dev_dependency_uses_workspace_version(self):
        dependency = {"name": "helper", "rename": "alias", "target": 'cfg( unix )'}
        manifest = {"target": {"cfg(unix)": {"dev-dependencies": {
            "alias": {"workspace": True}
        }}}}
        for declaration, expected in [
            ({"path": "helper"}, False),
            ({"path": "helper", "version": "*"}, True),
        ]:
            with self.subTest(declaration=declaration):
                self.assertEqual(check_publish_order.versioned_dev_dependency(
                    dependency, manifest, {"workspace": {"dependencies": {"alias": declaration}}}
                ), expected)

    def test_missing_dev_declaration_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "cannot find dev-dependency declaration 'helper'"):
            check_publish_order.versioned_dev_dependency({"name": "helper"}, {}, {})

    def test_explicit_wildcard_dev_dependency_still_requires_publication(self):
        consumer = package("consumer", "/repo/consumer/Cargo.toml",
                           dependencies=[("helper", "dev")])
        consumer["dependencies"][0].update(req="*", publish_omitted=False)
        graph = metadata([consumer, package("helper", "/repo/helper/Cargo.toml", publish=[])])
        problems, edges = check_publish_order.validate_publish_order(
            ["consumer"], graph, frozenset()
        )
        self.assertTrue(any("helper, which is omitted" in problem for problem in problems), problems)
        self.assertEqual(edges, 1)

    def test_managed_compiler_is_an_owned_dependency_published_before_engine(self):
        packages = [
            package("onnx-genai-llguidance", "/repo/vendor/llguidance/Cargo.toml"),
            package("onnx-genai-engine", "/repo/crates/onnx-genai-engine/Cargo.toml"),
        ]
        packages[1]["dependencies"] = [{"name":"onnx-genai-llguidance","path":"/repo/vendor/llguidance","req":"=0.1.0-dev.6"}]
        graph = metadata(packages)
        problems, edges = check_publish_order.validate_publish_order(
            ["onnx-genai-llguidance", "onnx-genai-engine"], graph, exclusions=frozenset()
        )
        self.assertEqual(problems, [])
        self.assertEqual(edges, 1)
        problems, _ = check_publish_order.validate_publish_order(
            ["onnx-genai-engine", "onnx-genai-llguidance"], graph, exclusions=frozenset()
        )
        self.assertTrue(any("published later" in problem for problem in problems), problems)

    def test_template_core_then_contrib_then_ort_are_versioned_owned_edges(self):
        core=package("onnx-genai-minijinja","/repo/crates/onnx-genai-minijinja/Cargo.toml")
        contrib=package("onnx-genai-minijinja-contrib","/repo/crates/onnx-genai-minijinja-contrib/Cargo.toml")
        ort=package("onnx-genai-ort","/repo/crates/onnx-genai-ort/Cargo.toml")
        def edge(target,kind=None):return {"name":target["name"],"path":str(Path(target["manifest_path"]).parent),"req":"=0.1.0-dev.6","kind":kind,"publish_omitted":False}
        contrib["dependencies"]=[edge(core),edge(core,"dev")]
        ort["dependencies"]=[edge(core),edge(contrib)]
        graph=metadata([core,contrib,ort])
        good=[core["name"],contrib["name"],ort["name"]]
        self.assertEqual(check_publish_order.validate_publish_order(good,graph,frozenset())[0],[])
        for order in ([contrib["name"],core["name"],ort["name"]],[core["name"],ort["name"],contrib["name"]]):
            errors,_=check_publish_order.validate_publish_order(order,graph,frozenset())
            self.assertTrue(any("published later" in error for error in errors),errors)

    def test_external_vendor_metadata_cannot_hide_a_missing_release_package(self):
        owned = package("consumer", "/repo/consumer/Cargo.toml")
        owned["dependencies"] = [{"name":"external","path":"/repo/vendor/external","req":"^1.9.1"}]
        graph = metadata([owned])
        graph["metadata"] = {"vendored-crates":["vendor/external/UPSTREAM.json"]}
        errors, _ = check_publish_order.validate_publish_order(["consumer"], graph, exclusions=frozenset())
        self.assertTrue(any("not a workspace package" in error for error in errors), errors)

    def test_nested_manifest_dependency_violation_is_detected(self):
        packages = [
            package(
                "onnx-genai-ort-sys",
                "/repo/crates/onnx-genai-ort/ort-sys/Cargo.toml",
                dependencies=[("onnx-genai-runtime-config", None)],
            ),
            package(
                "onnx-genai-runtime-config",
                "/repo/onnx-genai-runtime-config/Cargo.toml",
            ),
        ]
        graph = metadata(packages)

        problems, edges = check_publish_order.validate_publish_order(
            ["onnx-genai-ort-sys", "onnx-genai-runtime-config"],
            graph,
            frozenset(),
        )

        self.assertEqual(edges, 1)
        self.assertTrue(
            any("onnx-genai-runtime-config (#2)" in problem for problem in problems),
            problems,
        )

    def test_nested_manifest_dependency_first_order_is_valid(self):
        packages = [
            package("runtime-config", "/repo/crates/runtime-config/Cargo.toml"),
            package(
                "nested-sys",
                "/repo/crates/parent/sys/Cargo.toml",
                dependencies=[("runtime-config", None)],
            ),
        ]
        packages[0]["manifest_path"] = "/repo/runtime-config/Cargo.toml"
        graph = metadata(packages)

        problems, edges = check_publish_order.validate_publish_order(
            ["runtime-config", "nested-sys"], graph, frozenset()
        )

        self.assertEqual(problems, [])
        self.assertEqual(edges, 1)

    def test_duplicate_publish_entry_fails_closed(self):
        packages = [package("runtime-config", "/repo/crates/runtime-config/Cargo.toml")]
        graph = metadata(packages)

        problems, _ = check_publish_order.validate_publish_order(
            ["runtime-config", "runtime-config"], graph, frozenset()
        )

        self.assertIn("duplicate publish entries: runtime-config", problems)

    def test_dependency_omission_fails_closed(self):
        packages = [
            package("runtime-config", "/repo/runtime-config/Cargo.toml"),
            package(
                "nested-sys",
                "/repo/crates/parent/sys/Cargo.toml",
                dependencies=[("runtime-config", None)],
            ),
        ]
        graph = metadata(packages)

        problems, edges = check_publish_order.validate_publish_order(
            ["nested-sys"], graph, frozenset({"runtime-config"})
        )

        self.assertEqual(edges, 1)
        self.assertTrue(
            any("runtime-config, which is omitted" in problem for problem in problems),
            problems,
        )

    def test_unpublished_dev_dependency_is_not_part_of_release_order(self):
        packages = [
            package(
                "nested-sys",
                "/repo/crates/parent/sys/Cargo.toml",
                dependencies=[("test-helper", "dev")],
            ),
            package("test-helper", "/repo/test-helper/Cargo.toml", publish=[]),
        ]
        packages[0]["dependencies"][0]["publish_omitted"] = True
        graph = metadata(packages)

        problems, edges = check_publish_order.validate_publish_order(
            ["nested-sys"], graph, frozenset()
        )

        self.assertEqual(problems, [])
        self.assertEqual(edges, 0)

    def test_versioned_dev_dependency_must_be_published_first(self):
        packages = [
            package(
                "consumer",
                "/repo/consumer/Cargo.toml",
                dependencies=[("test-helper", "dev")],
            ),
            package("test-helper", "/repo/test-helper/Cargo.toml"),
        ]
        packages[0]["dependencies"][0]["req"] = "=0.1.0"
        graph = metadata(packages)

        problems, edges = check_publish_order.validate_publish_order(
            ["consumer", "test-helper"], graph, frozenset()
        )

        self.assertEqual(edges, 1)
        self.assertTrue(
            any("test-helper (#2), which is published later" in p for p in problems),
            problems,
        )

        problems, edges = check_publish_order.validate_publish_order(
            ["test-helper", "consumer"], graph, frozenset()
        )

        self.assertEqual(problems, [])
        self.assertEqual(edges, 1)

    def test_duplicate_workspace_package_name_fails_closed(self):
        packages = [
            package("same-name", "/repo/first/Cargo.toml"),
            package("same-name", "/repo/second/Cargo.toml"),
        ]

        problems, _ = check_publish_order.validate_publish_order(
            ["same-name"], metadata(packages), frozenset()
        )

        self.assertTrue(
            any("workspace package names are not unique" in problem for problem in problems),
            problems,
        )

    def test_missing_workspace_package_entry_fails_closed(self):
        packages = [package("runtime-config", "/repo/runtime-config/Cargo.toml")]
        graph = metadata(packages)
        graph["workspace_members"].append("path+file:///repo/missing#missing@0.1.0")

        problems, _ = check_publish_order.validate_publish_order(
            ["runtime-config"], graph, frozenset()
        )

        self.assertTrue(
            any("workspace members missing package entries" in problem for problem in problems),
            problems,
        )


if __name__ == "__main__":
    unittest.main()
