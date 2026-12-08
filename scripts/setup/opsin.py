"""Install the pinned OPSIN distribution for offline name resolution (Java 11+)."""
from optimil2.data.process.opsin import DIGEST, JAR, URL
from optimil2.data.raw.download import download_file

if __name__ == "__main__":
    download_file(URL, JAR, expected=DIGEST)
    print(JAR)
