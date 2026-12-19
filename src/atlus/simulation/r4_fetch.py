"""Resumable historical Geofabrik acquisition for pinned regions."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import osmium

OUT = Path("dataset/outputs/r4-osm/verified")
FILES = {"europe/cyprus": 31632252, "europe/luxembourg": 43845755, "asia/gcc-states": 230575978}
FILES.update(
    {"europe/bulgaria": 148393565, "europe/croatia": 177805448, "europe/romania": 289723825}
)
FILES.update(
    {
        "europe/macedonia": 25717754,
        "asia/jordan": 29301960,
        "asia/armenia": 48668193,
        "europe/estonia": 111492720,
    }
)
FILES.update(
    {
        "europe/albania": 47077099,
        "asia/azerbaijan": 41377068,
        "central-america/costa-rica": 35963941,
        "central-america/el-salvador": 33774507,
        "asia/lebanon": 47462096,
        "central-america/panama": 28878089,
    }
)
FILES.update(
    {
        "europe/georgia": 88699994,
        "central-america/haiti-and-domrep": 83835255,
        "europe/iceland": 61803968,
        "europe/latvia": 125564549,
        "europe/moldova": 76144159,
        "africa/namibia": 47412991,
        "africa/tunisia": 81465290,
        "south-america/uruguay": 52081406,
    }
)
FILES.update(
    {
        "europe/bosnia-herzegovina": 144361049,
        "central-america/guatemala": 127247241,
        "europe/serbia": 209977677,
    }
)
FILES.update(
    {
        "south-america/ecuador": 111048340,
        "asia/pakistan": 132634044,
    }
)
FILES.update({"north-america/us/puerto-rico": 69347303, "africa/egypt": 170281604})
FILES.update(
    {
        "asia/israel-and-palestine": 114320657,
        "asia/sri-lanka": 136319998,
    }
)
FILES.update(
    {
        "europe/lithuania": 205051390,
    }
)
FILES.update(
    {
        "africa/morocco": 235975770,
    }
)
FILES.update(
    {
        "asia/india/western-zone": 189735337,
        "africa/south-africa": 351918453,
    }
)
FILES.update(
    {
        "asia/india/southern-zone": 514394731,
    }
)
# Local reproducibility hashes. No publisher checksum is implied.
FILES["asia/thailand"] = 291721369
FILES["europe/portugal"] = 356060135
DIGESTS = {
    "europe/portugal": "d5dd64bf8fb511d9dfc341e0973b95ad2610deefd658db12d824caa87ac3d767",
    "asia/thailand": "4c24c4e6159f65cfec0c611815cac1257d70984da8b09ce84143c6f13eb059f0",
    "asia/india/southern-zone": "224d4937fb0652b1a28463d8c8ca88bfa41edad8aeac111220c39fb04612ff34",
    "asia/india/western-zone": "cdc6e9ccb469a7ed90e94c5a179f8d53534a0ef24aeb8ea0c76a503b54329562",
    "africa/south-africa": "3c952a88b0dc020ed813cb5ca1892d2bc169701ff7390ee2d47f4ce803974dff",
    "africa/morocco": "14348f7e0cf09a937690f5921315f3f6237a36b75b75726a6c27492fdc065b32",
    "europe/lithuania": "5910b6154db6268ca650e5cd3ac07be3c438976e135d55bb6b90ebb892a668e2",
    "asia/israel-and-palestine": "42211191a3df19a8a51e07363c1a216eb1659b4fe6395085556d66ddedb096b1",
    "asia/sri-lanka": "6587d9b077cb1649536771e8b5f5568ab4e8949069f001da7aed3f37a14524f8",
    "north-america/us/puerto-rico": "2281469178b7238ce6da60bb16fafbfb88b3363de009aa5d40114306a40c0d74",
    "africa/egypt": "145cad3737deb02a2a4b4c33cb571fe9af19140f3e362c52f52574b829df1a2e",
    "south-america/ecuador": "4a7abf6a8ec0cce3e9cf622fc0f75fb844fb5aebbd589191e037182842a1eb6d",
    "asia/pakistan": "3f873ffecb2c4e05803b293eddf8ae374e90cd86f5fed71cf06331066cf2590b",
    "europe/bosnia-herzegovina": "ce5532a84c9ff48dea1d3e691608cffceebac025a1c5041603dca94edc7d5a91",
    "central-america/guatemala": "c4e65ddad89a9752241f55b07f8a94f44691207a0165da84f7f5eef1429a7dee",
    "europe/serbia": "dcff9a56b6879f79f3d3e3807ae166ab2c30abcaa3cb475526b3015d94550328",
    "europe/georgia": "8368ef00132aca913d8fe8f58399f210a885c56ccc87ddcd995d364966972672",
    "central-america/haiti-and-domrep": "b06154b562cdc4beae58bbf060b8f4ef92209c6458b95e5c45cdbf93f753c78d",
    "europe/iceland": "4cfbf86eb5e947293eb5956726eaa1f570f7001da83ac99c10e199ca8332e454",
    "europe/latvia": "319cff44209a50c31a5c6fed07544352218466ddfd9b28f59aa094d5d7c076dd",
    "europe/moldova": "ef892af8ffd574c73725292c20b65ab5639bc32fef1fe4f614ec8291c85b9e43",
    "africa/namibia": "eafcf8a23aafe86fc42b956a7df1a1fc1480bfe2eb55f8b153330bc4e651fa39",
    "africa/tunisia": "18cd8d5b590f68661931b79dc4af79639df6bef06a248c376ef356cfd2ffad83",
    "south-america/uruguay": "e45653916b6fd5b9519100915e69d617782b6b40f89056146b10cc0d0c54a300",
    "europe/albania": "413c1d957fc721007c3366dbbb071de74d37e75db54e82397d1e7f3d31d129fa",
    "asia/azerbaijan": "20392b44bfa690cf6c941c20a5f5b86eeca1c6a0b69f2471bfb4b2e3b21d4703",
    "central-america/costa-rica": "8dcaf92598f0e273f683119a5a3d7eeef839be5ed72a0b73de8dcdb9f6310c58",
    "central-america/el-salvador": "83c85acc0587b3721ff5d79a8245208470b08f483a40dcd8cb9e148ed95d62fd",
    "asia/lebanon": "b8e5986302913009baf63bd6fd740087dac6f7d6a4c0033180653ad40d3537c5",
    "central-america/panama": "f008898d58ca5f9d173abe5098000c918dea94507cc076332cd2804405aaa3ad",
    "europe/estonia": "719ef4cdec09079d702c0e87362afb230effb8140e042e04ecdf79771e4d10a9",
    "europe/macedonia": "30445dd969654cbea3f93e58d79d2869f7bc4c04e4d191af9e9641bb3bca80c4",
    "asia/jordan": "28bb54b1ce89fbb983c425abb4772b7fa17fa6ac95527d39e3d23bbd3f8202c7",
    "asia/armenia": "90cf9cc7350fd03cc5fbcfef5cae6bac2c08f8f8ab1708b30d8df5d31ef7d979",
    "europe/romania": "42b39b3ee295ea4c618930f183301f6baf7d69374e91006d25cf3378e64feaf5",
    "europe/bulgaria": "9bad55ffca62d9f18107e71c00c2e962184cf21cc4a10e4119a25a9b29015c3d",
    "europe/croatia": "ade04dbe919d104233e89f3ffa011ef50a2cbabaf92fd0b650a4d75376447070",
    "europe/cyprus": "21ea5a63ab214e4508c79bfe45ebf75fc875d7ed2e01d0c5edeb0b2c5dc0e5b4",
    "europe/luxembourg": "992954b9f2e4c39a9d448eb3ac55457394f26c6942fb52886ac254104dde0da0",
    "asia/gcc-states": "3e0853bf6f339889a20f00e33f250455e0234ec41a1b8d9829dac826513c2914",
}


def fetch(region, size):
    name = region.split("/")[-1] + "-250101.osm.pbf"
    url = f"https://download.geofabrik.de/{region}/{name}"
    parts = OUT / (name + ".parts")
    parts.mkdir(exist_ok=True, parents=True)

    def piece(start):
        end = min(start + 8 * 1024**2, size) - 1
        file = parts / str(start)
        if not file.exists():
            tmp = file.with_suffix(".tmp")
            headers = subprocess.check_output(
                [
                    "curl.exe",
                    "-fsS",
                    "--max-time",
                    "900",
                    "--speed-time",
                    "120",
                    "--speed-limit",
                    "1024",
                    "--retry",
                    "4",
                    "--retry-all-errors",
                    "--range",
                    f"{start}-{end}",
                    url,
                    "-D",
                    "-",
                    "-o",
                    str(tmp),
                ]
            )
            if (
                f"content-range: bytes {start}-{end}/{size}" not in headers.decode().lower()
                or tmp.stat().st_size != end - start + 1
            ):
                raise ValueError("Response range mismatch")
            tmp.replace(file)
        return file

    dest = OUT / name
    if not dest.exists():
        tmp = dest.with_suffix(".partial")
        with ThreadPoolExecutor(2) as pool, tmp.open("wb") as f:
            for part in pool.map(piece, range(0, size, 8 * 1024**2)):
                with part.open("rb") as stream:
                    shutil.copyfileobj(stream, f)
        if tmp.stat().st_size != size:
            raise ValueError("Truncated file")
        tmp.replace(dest)
    reader = osmium.io.Reader(str(dest), osmium.osm.NOTHING)
    timestamp = reader.header().get("osmosis_replication_timestamp")
    reader.close()
    if dest.stat().st_size != size or not timestamp.startswith("2025-01-01"):
        raise ValueError((name, timestamp))
    with dest.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != DIGESTS[region]:
        raise ValueError("Archive digest mismatch")
    ways = sum(
        1
        for _ in osmium.FileProcessor(str(dest), osmium.osm.WAY).with_filter(
            osmium.filter.KeyFilter("highway")
        )
    )
    if not ways:
        raise ValueError("No highway data")
    record = dict(url=url, snapshot=timestamp, bytes=size, sha256=digest, highway_ways=ways)
    meta = dest.with_suffix(".json")
    if meta.exists() and json.loads(meta.read_bytes()) != record:
        raise ValueError("Changed source")
    meta.write_text(json.dumps(record, indent=2))
    print(record, flush=True)


if __name__ == "__main__":
    for k, v in FILES.items():
        fetch(k, v)
