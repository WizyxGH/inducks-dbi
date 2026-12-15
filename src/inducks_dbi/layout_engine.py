from typing import Optional, Tuple, Callable
from .layout_classifier import story_tiers, count_tiers, estimate_brokpg_from_image


def determine_story_layout(
    details: Optional[dict],
    item_pages: int,
    measure: Optional[Callable[[], str]] = None,
    last_page_bytes: Optional[bytes] = None,
    shared_page: bool = False,
) -> Tuple[str, int, str]:
    """
    pagel, pages et brokpg d'une histoire (Bolderbast xe18).
    - Si le nombre de planches correspond au nombre de pages indiqué sur Inducks,
      le nombre de bandes par page (rowsperpage) est renseigné, avec vérification par image.
    - Sinon, le nombre de bandes par page est mesuré sur les planches intérieures.
    - Si la dernière page (ou unique page) n'est occupée que partiellement ou partagée avec
      une autre entrée sur la même page, brokpg ('h', 'd', 'q', '2/3', '3/4') est calculé.
    """
    rows = details.get("rowsperpage", 0) if details else 0
    inducks_pages = details.get("pages", 0) if details else 0
    same_pages = (details is not None and inducks_pages > 0 and inducks_pages == item_pages)

    measured_tiers = measure() if measure else ""

    if same_pages and rows > 0:
        tiers = str(rows)
    elif measured_tiers:
        tiers = measured_tiers
    elif rows > 0:
        tiers = str(rows)
    else:
        tiers = ""

    layout = tiers if tiers else ""

    if details and details.get("brokpg"):
        return layout, details.get("pages", 0), details.get("brokpg")
    if same_pages:
        return layout, inducks_pages, " "
    if inducks_pages > 0 and inducks_pages < item_pages and (inducks_pages == 1 or item_pages - inducks_pages <= 3):
        return layout, inducks_pages, " "

    # Calcul visuel du brokpg (xe18) pour les entrées d'1 page partielle ou finissant sur une fraction
    if last_page_bytes and (shared_page or item_pages == 1):
        delta, vis_brokpg = estimate_brokpg_from_image(last_page_bytes)
        if vis_brokpg:
            entire = max(0, item_pages - 1) if delta == 0 else item_pages
            # xe18 : strip isolé sur une page de jeux/texte -> 0q (ou fraction mesurée), disposition 4 par défaut
            if entire == 0 and not layout:
                layout = "4"
            return layout, entire, vis_brokpg

    if shared_page and item_pages <= 1:
        # Bolderbast xe18 : entrée partielle partageant une page sans mesure plus fine -> 0q, 4 bandes
        return (layout or "4"), 0, "q"

    return layout, item_pages, " "
