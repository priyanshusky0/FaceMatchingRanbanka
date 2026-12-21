import numpy as np

from crossmatch.match import match_people


def vec(cos, axis, d=8):
    """Unit vector with the given cosine to e0, the rest along `axis`."""
    v = np.zeros(d, np.float32)
    v[0], v[axis] = cos, np.sqrt(1 - cos * cos)
    return v


E0 = vec(1.0, 1)


def person(video, face, body=E0):
    return {"video": video, "face": face, "body": body}


def test_same_face_in_three_videos_is_one_group():
    r = match_people([person(0, E0), person(1, vec(.9, 1)), person(2, vec(.9, 2)), person(2, vec(0, 3))])
    assert [g["members"] for g in r["groups"]] == [[0, 1, 2]] and r["groups"][0]["videos"] == 3


def test_different_faces_are_not_grouped_even_with_the_same_clothes():
    assert match_people([person(0, E0), person(1, vec(.2, 1))])["groups"] == []


def test_no_usable_face_is_listed_but_never_grouped():
    r = match_people([person(0, E0), person(1, None)])
    assert r["groups"] == [] and len(r["body_only"]) == 1


def test_only_the_mutual_best_pair_is_linked():
    r = match_people([person(0, E0), person(0, vec(.8, 1)), person(1, vec(.99, 2))])
    assert [g["members"] for g in r["groups"]] == [[0, 2]]


def test_no_chaining():
    # 0~1 and 0~2 match, but 1 and 2 do not match each other
    r = match_people([person(0, E0), person(1, vec(.65, 1)), person(2, -vec(-.65, 1))])
    assert [len(g["members"]) for g in r["groups"]] == [2]


def test_same_video_is_never_matched():
    assert match_people([person(0, E0), person(0, E0)]) == {"groups": [], "body_only": []}
